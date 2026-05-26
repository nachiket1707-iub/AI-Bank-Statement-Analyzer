import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import (
    Column, String, Float, Integer, DateTime, Text, Index,
    create_engine, text,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

load_dotenv()

# Default DB path lives at db/transactions.db relative to project root
_PROJECT_ROOT = Path(__file__).parent.parent
_DEFAULT_DB = f"sqlite:///{_PROJECT_ROOT / 'db' / 'transactions.db'}"
DATABASE_URL = os.getenv("DATABASE_URL", _DEFAULT_DB)


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"

    TransactionID = Column(String, primary_key=True, index=True)
    AccountID = Column(String, index=True)
    TransactionAmount = Column(Float)
    TransactionDate = Column(String, index=True)
    TransactionType = Column(String)
    Location = Column(String)
    MerchantID = Column(String)
    Channel = Column(String)
    CustomerAge = Column(Integer)
    CustomerOccupation = Column(String)
    TransactionDuration = Column(Integer)
    LoginAttempts = Column(Integer)
    AccountBalance = Column(Float)
    PreviousTransactionDate = Column(String, nullable=True)
    Category = Column(String, default="Uncategorized", index=True)
    RunID = Column(Integer, index=True)   # FK to analysis_runs.id


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    row_count = Column(Integer)
    insights_text = Column(Text, nullable=True)


# Composite index speeds up the most common dashboard query
Index("ix_transactions_date_category", Transaction.TransactionDate, Transaction.Category)


def get_engine():
    """Create (or reuse) the SQLAlchemy engine, ensuring the db/ dir exists."""
    db_path = DATABASE_URL.replace("sqlite:///", "")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(DATABASE_URL, connect_args={"check_same_thread": False})


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def create_tables():
    """Create all tables if they don't already exist."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Session:
    """FastAPI dependency — yields a DB session and closes it on exit."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------

def insert_transactions(df: pd.DataFrame, run_id: int, db: Session) -> int:
    """
    Bulk-insert cleaned transaction rows, skipping IDs already in the DB.
    Returns the number of rows actually inserted.
    """
    # Fetch existing IDs to avoid primary-key conflicts
    existing = {row[0] for row in db.execute(text("SELECT TransactionID FROM transactions")).fetchall()}

    records = []
    for _, row in df.iterrows():
        tid = str(row.get("TransactionID", ""))
        if tid in existing:
            continue
        records.append(Transaction(
            TransactionID=tid,
            AccountID=str(row.get("AccountID", "Unknown")),
            TransactionAmount=float(row.get("TransactionAmount", 0.0)),
            TransactionDate=str(row.get("TransactionDate", "Unknown")),
            TransactionType=str(row.get("TransactionType", "Unknown")),
            Location=str(row.get("Location", "Unknown")),
            MerchantID=str(row.get("MerchantID", "Unknown")),
            Channel=str(row.get("Channel", "Unknown")),
            CustomerAge=int(row.get("CustomerAge", 0)),
            CustomerOccupation=str(row.get("CustomerOccupation", "Unknown")),
            TransactionDuration=int(row.get("TransactionDuration", 0)),
            LoginAttempts=int(row.get("LoginAttempts", 0)),
            AccountBalance=float(row.get("AccountBalance", 0.0)),
            PreviousTransactionDate=str(row.get("PreviousTransactionDate", "Unknown")),
            Category=str(row.get("Category", "Uncategorized")),
            RunID=run_id,
        ))

    if records:
        db.bulk_save_objects(records)
        db.commit()

    return len(records)


def get_transactions(
    db: Session,
    account_id: Optional[str] = None,
    category: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> list[dict]:
    """
    Return transactions with optional filters applied.
    Dates are compared as strings (YYYY-MM-DD sorts correctly lexicographically).
    """
    query = db.query(Transaction)

    if account_id:
        query = query.filter(Transaction.AccountID == account_id)
    if category:
        query = query.filter(Transaction.Category == category)
    if start_date:
        query = query.filter(Transaction.TransactionDate >= start_date)
    if end_date:
        query = query.filter(Transaction.TransactionDate <= end_date)

    rows = query.order_by(Transaction.TransactionDate.desc()).offset(skip).limit(limit).all()
    return [row.__dict__ for row in rows]


def get_summary_stats(db: Session) -> dict:
    """
    Aggregate spend by category, top-5 merchants by volume, and monthly totals.
    Returns a dict consumed directly by the /summary endpoint and Streamlit.
    """
    # Spend by category (Debit only)
    cat_rows = db.execute(text("""
        SELECT Category, SUM(TransactionAmount) as total
        FROM transactions
        WHERE TransactionType = 'Debit'
        GROUP BY Category
        ORDER BY total DESC
    """)).fetchall()
    spend_by_category = {r[0]: round(r[1], 2) for r in cat_rows}

    # Top 5 merchants by transaction count
    merchant_rows = db.execute(text("""
        SELECT MerchantID, COUNT(*) as cnt, SUM(TransactionAmount) as total
        FROM transactions
        GROUP BY MerchantID
        ORDER BY cnt DESC
        LIMIT 5
    """)).fetchall()
    top_merchants = [{"merchant": r[0], "count": r[1], "total": round(r[2], 2)} for r in merchant_rows]

    # Monthly debit/credit totals (YYYY-MM extracted from TransactionDate)
    monthly_rows = db.execute(text("""
        SELECT SUBSTR(TransactionDate, 1, 7) as month,
               SUM(CASE WHEN TransactionType = 'Debit'  THEN TransactionAmount ELSE 0 END) as debit_total,
               SUM(CASE WHEN TransactionType = 'Credit' THEN TransactionAmount ELSE 0 END) as credit_total
        FROM transactions
        WHERE TransactionDate != 'Unknown'
        GROUP BY month
        ORDER BY month
    """)).fetchall()
    monthly_totals = [{"month": r[0], "debit": round(r[1], 2), "credit": round(r[2], 2)} for r in monthly_rows]

    # Overall KPIs
    kpi_row = db.execute(text("""
        SELECT COUNT(*),
               SUM(CASE WHEN TransactionType = 'Debit'  THEN TransactionAmount ELSE 0 END),
               SUM(CASE WHEN TransactionType = 'Credit' THEN TransactionAmount ELSE 0 END),
               AVG(TransactionAmount)
        FROM transactions
    """)).fetchone()

    return {
        "total_transactions": kpi_row[0] or 0,
        "total_spend": round(kpi_row[1] or 0, 2),
        "total_income": round(kpi_row[2] or 0, 2),
        "avg_transaction": round(kpi_row[3] or 0, 2),
        "spend_by_category": spend_by_category,
        "top_merchants": top_merchants,
        "monthly_totals": monthly_totals,
    }


def save_analysis_run(filename: str, insights_text: str, row_count: int, db: Session) -> int:
    """Insert a new analysis_run record and return its auto-generated ID."""
    run = AnalysisRun(
        filename=filename,
        uploaded_at=datetime.utcnow(),
        row_count=row_count,
        insights_text=insights_text,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run.id


def get_analysis_run(run_id: int, db: Session) -> Optional[AnalysisRun]:
    """Fetch a single analysis_run by its ID."""
    return db.query(AnalysisRun).filter(AnalysisRun.id == run_id).first()


# Auto-create tables when this module is first imported
create_tables()
