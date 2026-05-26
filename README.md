# AI Bank Statement Analyzer

Upload a messy bank-transaction CSV and get back clean, categorized data, AI-generated financial insights, and an interactive dashboard — all in under a minute.

---

## What it does

| Step | What happens |
|------|--------------|
| **Upload** | Drop any bank-statement CSV onto the dashboard |
| **Clean** | Pandas normalizes dates, fills nulls, deduplicates rows |
| **Categorize** | Claude (Sonnet) reads every transaction and assigns a spending category |
| **Insights** | Claude generates 5 analyst-grade observations about your spending patterns |
| **Explore** | Filter, search, and download your transactions; view charts and KPI cards |

---

## Dashboard pages

### Upload & Analyze
Upload your CSV and kick off the AI pipeline. Results are saved to a local SQLite database — you can navigate away immediately once analysis completes.

### Transaction Explorer
Browse every transaction with sidebar filters: account ID, category, date range, and row limit. Download the filtered set as CSV.

### Insights & Analytics
Read the AI-generated bullet-point insights alongside two charts — spending by category (bar) and monthly debit trend (line) — plus a top-5 merchant table.

### Summary Stats
Four KPI cards (total transactions, total spend, total income, average transaction) with a category breakdown pie chart and a grouped monthly debit-vs-credit bar chart.

---

## Quick start

### 1. Clone and set up a virtual environment

```bash
git clone <repo-url>
cd ai-bank-statement-analyzer
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your Anthropic API key

```bash
cp .env.example .env
# Open .env and set ANTHROPIC_API_KEY=sk-ant-...
```

### 4. Start the FastAPI backend

```bash
uvicorn backend.api:app --reload --port 8000
```

### 5. Start the Streamlit dashboard (new terminal)

```bash
streamlit run frontend/app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

---

## Using the app

1. Go to **Upload & Analyze** and upload `data/bank_transactions_data_2.csv` (or your own CSV)
2. Click **Run Analysis** — the pipeline runs in the background and takes ~15 seconds for 100 rows
3. Once complete, open **Transaction Explorer** — transactions load automatically
4. Switch to **Insights & Analytics**, enter your Run ID, and click **Load insights**
5. Check **Summary Stats** for a full financial overview

---

## API endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload CSV, run pipeline, store results |
| `GET` | `/transactions` | List transactions (filters: `account_id`, `category`, `start_date`, `end_date`, `skip`, `limit`) |
| `GET` | `/insights/{run_id}` | AI insights for a specific upload run |
| `GET` | `/summary` | Aggregate KPIs, category breakdown, top merchants, monthly totals |
| `GET` | `/health` | Health check |

```bash
# Upload via curl
curl -X POST http://localhost:8000/upload \
  -F "file=@data/bank_transactions_data_2.csv"

# Fetch transactions filtered by category
curl "http://localhost:8000/transactions?category=Shopping&limit=20"
```

---

## Project structure

```
ai-bank-statement-analyzer/
├── backend/
│   ├── api.py             # FastAPI app — all REST endpoints
│   ├── ingest.py          # CSV cleaning pipeline (pandas)
│   ├── llm_processor.py   # Claude — batch categorization + insights
│   └── database.py        # SQLAlchemy schema + CRUD (SQLite)
├── frontend/
│   └── app.py             # Streamlit 4-page dashboard
├── prompts/
│   └── categorize.txt     # Prompt templates for categorization and insights
├── data/
│   └── bank_transactions_data_2.csv
├── db/                    # SQLite database (auto-created on first upload)
├── requirements.txt
└── .env.example
```

---

## Tech stack

- **FastAPI** — REST backend, async endpoints, Pydantic validation
- **SQLAlchemy + SQLite** — persistent storage for transactions and analysis runs
- **Anthropic Claude (Sonnet)** — LLM categorization and insight generation
- **pandas** — CSV cleaning, deduplication, type normalization
- **Streamlit** — interactive multi-page dashboard
- **Plotly** — bar, line, and pie charts
