import pandas as pd
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# Columns that should exist after loading (adapted to actual CSV schema)
REQUIRED_COLUMNS = [
    "TransactionID", "AccountID", "TransactionAmount", "TransactionDate",
    "TransactionType", "Location", "MerchantID", "Channel",
    "CustomerAge", "CustomerOccupation", "TransactionDuration",
    "LoginAttempts", "AccountBalance",
]

STRING_COLUMNS = ["TransactionID", "AccountID", "TransactionType", "Location",
                  "MerchantID", "Channel", "CustomerOccupation"]

NUMERIC_COLUMNS = ["TransactionAmount", "CustomerAge", "TransactionDuration",
                   "LoginAttempts", "AccountBalance"]


def load_csv(filepath: str | Path) -> pd.DataFrame:
    """Read the raw CSV from disk and return a DataFrame."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    logger.info(f"Loaded {len(df)} rows from {path.name}")
    return df


def standardize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse TransactionDate (and PreviousTransactionDate if present) into
    YYYY-MM-DD strings, coercing unparseable values to NaT then 'Unknown'.
    """
    for col in ["TransactionDate", "PreviousTransactionDate"]:
        if col not in df.columns:
            continue
        df[col] = pd.to_datetime(df[col], errors="coerce")
        df[col] = df[col].dt.strftime("%Y-%m-%d").fillna("Unknown")
    return df


def normalize_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and apply title case to all string columns."""
    for col in STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with duplicate TransactionIDs, keeping the first."""
    before = len(df)
    df = df.drop_duplicates(subset=["TransactionID"], keep="first")
    removed = before - len(df)
    if removed:
        logger.info(f"Dropped {removed} duplicate TransactionID rows")
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values:
    - Numeric columns → column median
    - String columns  → 'Unknown'
    """
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            median_val = df[col].median()
            null_count = df[col].isna().sum()
            if null_count:
                logger.info(f"Filling {null_count} nulls in '{col}' with median={median_val:.2f}")
            df[col] = df[col].fillna(median_val)

    for col in STRING_COLUMNS:
        if col in df.columns:
            null_count = df[col].isna().sum()
            if null_count:
                logger.info(f"Filling {null_count} nulls in '{col}' with 'Unknown'")
            df[col] = df[col].replace("Nan", "Unknown").fillna("Unknown")

    return df


def enforce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Cast numeric columns to float/int and ensure TransactionID is a string."""
    for col in ["TransactionAmount", "AccountBalance"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(2)

    for col in ["CustomerAge", "TransactionDuration", "LoginAttempts"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["TransactionID"] = df["TransactionID"].astype(str)
    return df


def add_category_placeholder(df: pd.DataFrame) -> pd.DataFrame:
    """Add an empty Category column that the LLM will fill."""
    if "Category" not in df.columns:
        df["Category"] = "Uncategorized"
    return df


def run_pipeline(filepath: str | Path) -> pd.DataFrame:
    """
    Full cleaning pipeline: load → standardize dates → normalize strings
    → drop duplicates → fill nulls → enforce types → add category placeholder.
    Returns a clean DataFrame ready for LLM processing and DB insertion.
    """
    df = load_csv(filepath)
    df = standardize_dates(df)
    df = normalize_strings(df)
    df = drop_duplicates(df)
    df = fill_missing_values(df)
    df = enforce_types(df)
    df = add_category_placeholder(df)

    # Drop columns the DB doesn't need (IP address for privacy)
    for col in ["IP Address", "DeviceID"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    logger.info(f"Pipeline complete — {len(df)} clean rows ready")
    return df


