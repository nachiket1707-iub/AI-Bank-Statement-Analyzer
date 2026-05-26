import io
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

# Allow running from project root OR from inside backend/
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.database import (
    get_db,
    get_summary_stats,
    get_transactions,
    get_analysis_run,
    insert_transactions,
    save_analysis_run,
)
from backend.ingest import run_pipeline
from backend.llm_processor import run_full_pipeline

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Bank Statement Analyzer",
    description="Ingest messy bank CSVs, auto-categorize with an LLM, and explore via REST.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    run_id: int
    rows_processed: int
    status: str
    message: str


class TransactionOut(BaseModel):
    TransactionID: str
    AccountID: str
    TransactionAmount: float
    TransactionDate: str
    TransactionType: str
    Location: str
    MerchantID: str
    Channel: str
    CustomerAge: int
    CustomerOccupation: str
    TransactionDuration: int
    LoginAttempts: int
    AccountBalance: float
    Category: str

    class Config:
        from_attributes = True


class InsightsResponse(BaseModel):
    run_id: int
    filename: str
    uploaded_at: str
    row_count: int
    insights: str


class SummaryResponse(BaseModel):
    total_transactions: int
    total_spend: float
    total_income: float
    avg_transaction: float
    spend_by_category: dict
    top_merchants: list
    monthly_totals: list


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/upload", response_model=UploadResponse, summary="Upload and analyze a bank statement CSV")
async def upload_csv(
    file: UploadFile = File(..., description="Bank statement CSV file"),
    db: Session = Depends(get_db),
):
    """
    Accept a CSV upload, run the full cleaning + LLM pipeline, persist results,
    and return a run_id that can be used to fetch insights later.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    # Read uploaded bytes into a temporary file-like object for pandas
    raw_bytes = await file.read()
    try:
        raw_df = pd.read_csv(io.StringIO(raw_bytes.decode("utf-8")))
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {exc}")

    if raw_df.empty:
        raise HTTPException(status_code=422, detail="Uploaded CSV is empty.")

    # Save to a temp path so ingest.run_pipeline can work on it
    tmp_path = Path("/tmp") / file.filename
    tmp_path.write_bytes(raw_bytes)

    try:
        logger.info(f"Running ingest pipeline on {file.filename}")
        clean_df = run_pipeline(tmp_path)

        logger.info("Running LLM pipeline…")
        categorized_df, insights_text = run_full_pipeline(clean_df)

        run_id = save_analysis_run(
            filename=file.filename,
            insights_text=insights_text,
            row_count=len(categorized_df),
            db=db,
        )
        rows_inserted = insert_transactions(categorized_df, run_id=run_id, db=db)

    except Exception as exc:
        logger.exception("Pipeline failed")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")
    finally:
        tmp_path.unlink(missing_ok=True)

    return UploadResponse(
        run_id=run_id,
        rows_processed=rows_inserted,
        status="success",
        message=f"Processed {rows_inserted} rows from {file.filename}.",
    )


@app.get("/transactions", response_model=list[TransactionOut], summary="List transactions with optional filters")
async def list_transactions(
    account_id: Optional[str] = Query(None, description="Filter by AccountID"),
    category: Optional[str] = Query(None, description="Filter by Category"),
    start_date: Optional[str] = Query(None, description="Start date YYYY-MM-DD"),
    end_date: Optional[str] = Query(None, description="End date YYYY-MM-DD"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    """Return a paginated, optionally filtered list of stored transactions."""
    rows = get_transactions(
        db,
        account_id=account_id,
        category=category,
        start_date=start_date,
        end_date=end_date,
        skip=skip,
        limit=limit,
    )
    # Strip SQLAlchemy internal state key
    cleaned = [{k: v for k, v in r.items() if k != "_sa_instance_state"} for r in rows]
    return cleaned


@app.get("/insights/{run_id}", response_model=InsightsResponse, summary="Get LLM insights for an upload run")
async def get_insights(run_id: int, db: Session = Depends(get_db)):
    """Retrieve the LLM-generated financial insights for a specific upload."""
    run = get_analysis_run(run_id, db)
    if not run:
        raise HTTPException(status_code=404, detail=f"No analysis run found with id={run_id}")
    return InsightsResponse(
        run_id=run.id,
        filename=run.filename,
        uploaded_at=run.uploaded_at.isoformat(),
        row_count=run.row_count,
        insights=run.insights_text or "No insights available.",
    )


@app.get("/summary", response_model=SummaryResponse, summary="Aggregate stats across all transactions")
async def summary(db: Session = Depends(get_db)):
    """Return KPIs, category breakdown, top merchants, and monthly totals."""
    stats = get_summary_stats(db)
    return SummaryResponse(**stats)


@app.get("/health", summary="Health check")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=True)
