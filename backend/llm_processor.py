import json
import logging
import time
from pathlib import Path
from typing import Optional

import anthropic
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"
BATCH_SIZE = 50      # transactions per LLM call (~1,300 tokens each)
INTER_BATCH_SLEEP = 4.0  # seconds between batches — keeps us ~15 batches/min = ~19k TPM, safely under 30k limit
MAX_RETRIES = 3
BACKOFF_BASE = 2.0   # seconds — doubles each retry

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def _load_prompt(name: str) -> str:
    """Read a prompt template file from the prompts/ directory."""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text()


def _call_with_retry(client: anthropic.Anthropic, **kwargs) -> anthropic.types.Message:
    """
    Call client.messages.create with exponential backoff on transient errors.
    Raises the last exception if all retries are exhausted.
    """
    last_exc: Optional[Exception] = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return client.messages.create(**kwargs)
        except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.APIStatusError) as exc:
            last_exc = exc
            wait = BACKOFF_BASE ** attempt
            logger.warning(f"LLM call failed (attempt {attempt}/{MAX_RETRIES}): {exc}. Retrying in {wait}s…")
            time.sleep(wait)
    raise last_exc


# ---------------------------------------------------------------------------
# Task A — Batch categorization
# ---------------------------------------------------------------------------

def _build_categorization_prompt(batch: list[dict]) -> str:
    """Combine the prompt template with a JSON-encoded transaction batch."""
    template = _load_prompt("categorize.txt")
    batch_json = json.dumps(batch, indent=2)
    return (
        f"{template}\n\n"
        "## Transactions to categorize\n"
        f"{batch_json}"
    )


def _parse_categories(response_text: str, batch: list[dict]) -> dict[str, str]:
    """
    Parse the LLM JSON response into a {TransactionID: Category} dict.
    Falls back to 'Other' for any IDs missing from a malformed response.
    """
    fallback = {t["TransactionID"]: "Other" for t in batch}
    try:
        # Strip markdown fences if the model added them despite instructions
        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        items = json.loads(cleaned.strip())
        return {item["TransactionID"]: item["Category"] for item in items}
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        logger.warning(f"Failed to parse categorization response: {exc}. Using fallback 'Other'.")
        return fallback


def categorize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Categorize transactions sequentially, one batch of BATCH_SIZE at a time,
    sleeping INTER_BATCH_SLEEP seconds between each call to stay under the
    30k input-tokens-per-minute rate limit (~50 tx × ~25 tok = ~1,300 tok/batch,
    so 4s sleep → ~15 batches/min = ~19k TPM).
    """
    client = anthropic.Anthropic()
    records = df[["TransactionID", "MerchantID", "Location", "TransactionType", "TransactionAmount"]].to_dict("records")
    total = len(records)
    batches = [records[i: i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]
    total_batches = len(batches)
    logger.info(f"Categorizing {total} transactions — {total_batches} batches of {BATCH_SIZE}, sequential")

    all_categories: dict[str, str] = {}

    for idx, batch in enumerate(batches):
        prompt = _build_categorization_prompt(batch)
        try:
            response = _call_with_retry(
                client,
                model=MODEL,
                max_tokens=2048,
                messages=[{"role": "user", "content": prompt}],
            )
            all_categories.update(_parse_categories(response.content[0].text, batch))
            logger.info(f"Batch {idx + 1}/{total_batches} done")
        except Exception as exc:
            logger.error(f"Batch {idx + 1}/{total_batches} failed: {exc}")
            all_categories.update({t["TransactionID"]: "Other" for t in batch})

        # Respect rate limit — skip sleep after the last batch
        if idx < total_batches - 1:
            time.sleep(INTER_BATCH_SLEEP)

    category_series = pd.Series(all_categories, name="Category")
    df = df.set_index("TransactionID")
    df["Category"] = category_series.reindex(df.index).fillna("Other")
    df = df.reset_index()

    logger.info(f"Categorization complete — {len(all_categories)} transactions categorized")
    return df


# ---------------------------------------------------------------------------
# Task B — Insights generation
# ---------------------------------------------------------------------------

def _build_insights_prompt(summary: dict) -> str:
    """Embed dataset summary stats into the insights section of the prompt."""
    template = _load_prompt("categorize.txt")
    summary_json = json.dumps(summary, indent=2)
    return (
        f"{template}\n\n"
        "## Dataset Summary\n"
        f"{summary_json}\n\n"
        "Generate exactly 5 bullet-point insights for a financial analyst."
    )


def generate_insights(df: pd.DataFrame) -> str:
    """
    Compute summary statistics from the DataFrame and ask the LLM to produce
    5 analyst-grade insights. Returns plain-text bullet points.
    """
    client = anthropic.Anthropic()

    debits = df[df["TransactionType"].str.lower() == "debit"]
    credits = df[df["TransactionType"].str.lower() == "credit"]

    spend_by_category = (
        debits.groupby("Category")["TransactionAmount"]
        .sum()
        .round(2)
        .to_dict()
    )

    top_merchants = (
        df.groupby("MerchantID")
        .agg(count=("TransactionID", "count"), total=("TransactionAmount", "sum"))
        .nlargest(5, "count")
        .reset_index()
        .rename(columns={"MerchantID": "merchant_id"})
        .assign(total=lambda x: x["total"].round(2))
        .to_dict("records")
    )

    # Monthly breakdown (only rows with valid dates)
    valid_dates = df[df["TransactionDate"] != "Unknown"].copy()
    valid_dates["month"] = valid_dates["TransactionDate"].str[:7]
    monthly = (
        valid_dates.groupby(["month", "TransactionType"])["TransactionAmount"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"Debit": "debit_total", "Credit": "credit_total"})
        .round(2)
        .to_dict("records")
    )

    channel_breakdown = df["Channel"].value_counts().to_dict()

    date_min = valid_dates["TransactionDate"].min() if len(valid_dates) else "N/A"
    date_max = valid_dates["TransactionDate"].max() if len(valid_dates) else "N/A"

    summary = {
        "date_range": {"start": date_min, "end": date_max},
        "total_transactions": len(df),
        "total_spend": round(debits["TransactionAmount"].sum(), 2),
        "total_income": round(credits["TransactionAmount"].sum(), 2),
        "spend_by_category": spend_by_category,
        "top_merchants": top_merchants,
        "monthly_totals": monthly[:12],  # cap at 12 months to avoid token bloat
        "avg_transaction_amount": round(df["TransactionAmount"].mean(), 2),
        "channel_breakdown": channel_breakdown,
    }

    prompt = _build_insights_prompt(summary)

    try:
        response = _call_with_retry(
            client,
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        insights = response.content[0].text.strip()
        logger.info("Insights generation complete.")
        return insights
    except Exception as exc:
        logger.error(f"Insights generation failed: {exc}")
        return "• Insights could not be generated at this time. Please check your API key and try again."


def run_full_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Convenience wrapper: categorize all transactions, then generate insights.
    Returns (categorized_df, insights_text).
    """
    df = categorize_transactions(df)
    insights = generate_insights(df)
    return df, insights
