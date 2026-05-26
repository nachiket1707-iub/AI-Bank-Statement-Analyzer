import os
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="AI Bank Statement Analyzer",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

CATEGORY_COLORS = {
    "Food & Dining": "#FF6B6B",
    "Shopping": "#4ECDC4",
    "Transport": "#45B7D1",
    "Entertainment": "#96CEB4",
    "Healthcare": "#FFEAA7",
    "Utilities": "#DDA0DD",
    "Income": "#98FB98",
    "Transfer": "#87CEEB",
    "Subscription": "#F0A500",
    "Other": "#C0C0C0",
    "Uncategorized": "#808080",
}


def api_get(path: str, params: dict | None = None) -> dict | list | None:
    """GET from the FastAPI backend; returns None on error and shows st.error."""
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot reach API at {API_BASE}. Is the FastAPI server running?")
    except requests.exceptions.HTTPError as exc:
        st.error(f"API error {exc.response.status_code}: {exc.response.text}")
    except Exception as exc:
        st.error(f"Unexpected error: {exc}")
    return None


def kpi_card(col, label: str, value: str, delta: str = ""):
    """Render a KPI metric card inside a Streamlit column."""
    with col:
        st.metric(label=label, value=value, delta=delta if delta else None)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style='text-align:center; padding: 1rem 0 0.5rem 0;'>
            <div style='font-size:2.4rem;'>🏦</div>
            <div style='font-size:1.1rem; font-weight:700; letter-spacing:0.02em;
                        color:#E8F4FD; margin-top:4px;'>AI Bank Statement</div>
            <div style='font-size:1.1rem; font-weight:700; letter-spacing:0.02em;
                        color:#4ECDC4;'>Analyzer</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<hr style='margin:0.75rem 0; border-color:#2d3d50;'>", unsafe_allow_html=True)

    NAV_ITEMS = {
        "📤  Upload & Analyze":      "Upload & Analyze",
        "🔍  Transaction Explorer":  "Transaction Explorer",
        "💡  Insights & Analytics":  "Insights & Analytics",
        "📊  Summary Stats":         "Summary Stats",
    }
    page_label = st.radio(
        "nav",
        list(NAV_ITEMS.keys()),
        label_visibility="collapsed",
    )
    page = NAV_ITEMS[page_label]

    st.markdown("<hr style='margin:0.75rem 0; border-color:#2d3d50;'>", unsafe_allow_html=True)

    health = api_get("/health")
    if health:
        st.markdown(
            "<div style='display:flex;align-items:center;gap:6px;font-size:0.78rem;color:#7fba84;'>"
            "<span style='font-size:0.6rem;'>●</span> API connected</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='display:flex;align-items:center;gap:6px;font-size:0.78rem;color:#e07070;'>"
            "<span style='font-size:0.6rem;'>●</span> API offline</div>",
            unsafe_allow_html=True,
        )
    st.caption(f"`{API_BASE}`")


# ===========================================================================
# Page 1 — Upload & Analyze
# ===========================================================================
if page == "Upload & Analyze":
    st.title("📤 Upload & Analyze")
    st.markdown(
        "Upload a bank statement CSV. The pipeline will **clean your data**, "
        "**categorize transactions with AI**, and **store results** for exploration."
    )

    st.info(
        "Once analysis completes, all results are saved to the database. "
        "You can navigate freely between pages — the file does not need to remain uploaded.",
        icon="ℹ️",
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Expects columns: TransactionID, AccountID, TransactionAmount, TransactionDate, etc.",
    )

    if uploaded_file is not None:
        st.info(f"File ready: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("🚀 Run Analysis", type="primary"):
            with st.spinner("Uploading and running LLM pipeline… this may take a minute."):
                try:
                    response = requests.post(
                        f"{API_BASE}/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")},
                        timeout=300,
                    )
                    response.raise_for_status()
                    result = response.json()

                    st.success(
                        f"✅ Done! Processed **{result['rows_processed']}** rows — "
                        f"Run ID: `{result['run_id']}`"
                    )
                    st.session_state["last_run_id"] = result["run_id"]
                    # Clear cached explorer data so new transactions load fresh
                    st.session_state.pop("tx_data", None)
                    st.session_state.pop("tx_filters", None)
                    st.balloons()

                    st.markdown("Use the sidebar to navigate to **Transaction Explorer** or **Insights & Analytics**.")

                    with st.expander("Full API response"):
                        st.json(result)

                except requests.exceptions.ConnectionError:
                    st.error(f"Cannot reach the API at {API_BASE}. Start it with:\n```\nuvicorn backend.api:app --port 8000\n```")
                except requests.exceptions.HTTPError as exc:
                    st.error(f"API error {exc.response.status_code}: {exc.response.text}")
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    with st.expander("ℹ️ What happens during analysis?"):
        st.markdown("""
1. **Ingest** — pandas loads and cleans the CSV (dedup, date normalization, null fill)
2. **LLM Categorization** — Claude assigns a category to each transaction in batches of 20
3. **Insights** — Claude generates 5 bullet-point financial insights from aggregate stats
4. **Store** — results are written to SQLite for fast dashboard queries
        """)


# ===========================================================================
# Page 2 — Transaction Explorer
# ===========================================================================
elif page == "Transaction Explorer":
    st.title("🔍 Transaction Explorer")

    with st.sidebar:
        st.subheader("Filters")
        account_id = st.text_input("Account ID", placeholder="e.g. AC00128")
        category = st.selectbox(
            "Category",
            [""] + list(CATEGORY_COLORS.keys()),
            format_func=lambda x: "All categories" if x == "" else x,
        )
        today = date.today()
        date_range = st.date_input(
            "Date range",
            value=(date(2020, 1, 1), today),
            max_value=today,
        )
        limit = st.slider("Max rows", 50, 500, 100, step=50)
        apply = st.button("Apply filters", type="primary")
        if st.button("Clear filters"):
            for k in ["tx_data", "tx_filters"]:
                st.session_state.pop(k, None)
            st.rerun()

    current_filters = {"account_id": account_id, "category": category,
                       "date_range": str(date_range), "limit": limit}
    filters_changed = current_filters != st.session_state.get("tx_filters")

    if apply or filters_changed or "tx_data" not in st.session_state:
        params = {"limit": limit, "skip": 0}
        if account_id:
            params["account_id"] = account_id
        if category:
            params["category"] = category
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            params["start_date"] = str(date_range[0])
            params["end_date"] = str(date_range[1])

        with st.spinner("Fetching transactions…"):
            data = api_get("/transactions", params=params)

        if data is not None:
            st.session_state["tx_data"] = data
            st.session_state["tx_filters"] = current_filters

    data = st.session_state.get("tx_data", [])
    if data:
        df = pd.DataFrame(data)

        # Color-code Category column
        def color_category(val):
            color = CATEGORY_COLORS.get(val, "#C0C0C0")
            return f"background-color: {color}22; color: {color}; font-weight: bold;"

        styled = df.style.map(color_category, subset=["Category"]) if "Category" in df.columns else df
        st.dataframe(styled, use_container_width=True, height=500)

        col_dl, col_cnt = st.columns([1, 4])
        with col_dl:
            csv_bytes = df.to_csv(index=False).encode()
            st.download_button("⬇ Download CSV", csv_bytes, "filtered_transactions.csv", "text/csv")
        with col_cnt:
            st.caption(f"{len(df)} rows shown · adjust filters and click **Apply filters** to narrow results")
    else:
        st.info("No transactions found. Make sure the date range covers your data (e.g. 2023) and upload a CSV first.")


# ===========================================================================
# Page 3 — Insights & Analytics
# ===========================================================================
elif page == "Insights & Analytics":
    st.title("💡 Insights & Analytics")

    # Run ID selector
    run_id_input = st.number_input(
        "Run ID (from upload)",
        min_value=1,
        value=st.session_state.get("last_run_id", 1),
        step=1,
    )

    col_load, _ = st.columns([1, 4])
    with col_load:
        load_insights = st.button("Load insights", type="primary")

    if load_insights:
        with st.spinner("Fetching insights…"):
            insights_data = api_get(f"/insights/{run_id_input}")
        if insights_data:
            st.session_state["insights_data"] = insights_data

    insights_data = st.session_state.get("insights_data")
    if insights_data:
        st.markdown(f"**File:** `{insights_data['filename']}` · **Rows:** {insights_data['row_count']} · **Run:** {insights_data['uploaded_at'][:10]}")
        st.markdown("---")
        st.subheader("🤖 AI-Generated Insights")

        raw_insights = insights_data.get("insights", "")
        bullets = [line.strip() for line in raw_insights.split("\n") if line.strip().startswith("•")]
        if bullets:
            for bullet in bullets:
                st.markdown(
                    f"""<div style='background:#1e2a3a;border-left:4px solid #4ECDC4;
                    padding:12px 16px;border-radius:6px;margin:8px 0;font-size:15px;'>
                    {bullet}</div>""",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(raw_insights)

    st.markdown("---")

    # Charts use /summary endpoint (not tied to a specific run)
    st.subheader("📈 Charts")
    with st.spinner("Loading analytics…"):
        summary = api_get("/summary")

    if summary:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Spending by Category**")
            cat_df = pd.DataFrame(
                list(summary["spend_by_category"].items()),
                columns=["Category", "Amount"],
            ).sort_values("Amount", ascending=False)
            if not cat_df.empty:
                fig_bar = px.bar(
                    cat_df, x="Category", y="Amount",
                    color="Category",
                    color_discrete_map=CATEGORY_COLORS,
                    labels={"Amount": "Total Spend ($)"},
                    height=350,
                )
                fig_bar.update_layout(showlegend=False, margin=dict(t=20, b=20))
                st.plotly_chart(fig_bar, use_container_width=True)

        with col2:
            st.markdown("**Daily Spending Over Time**")
            monthly = summary.get("monthly_totals", [])
            if monthly:
                m_df = pd.DataFrame(monthly)
                fig_line = px.line(
                    m_df, x="month", y="debit",
                    markers=True,
                    labels={"month": "Month", "debit": "Debit Total ($)"},
                    height=350,
                )
                fig_line.update_layout(margin=dict(t=20, b=20))
                st.plotly_chart(fig_line, use_container_width=True)
            else:
                st.info("No monthly data available yet.")

        st.subheader("🏪 Top 5 Merchants")
        merchants = summary.get("top_merchants", [])
        if merchants:
            m_df = pd.DataFrame(merchants)
            m_df.columns = ["Merchant ID", "Transaction Count", "Total Amount ($)"]
            st.dataframe(m_df, use_container_width=True, hide_index=True)
    else:
        st.info("No data yet. Upload a CSV first.")


# ===========================================================================
# Page 4 — Summary Stats
# ===========================================================================
elif page == "Summary Stats":
    st.title("📊 Summary Stats")

    with st.spinner("Loading summary…"):
        summary = api_get("/summary")

    if not summary:
        st.info("No data yet — upload a CSV on the Upload page first.")
        st.stop()

    # KPI row
    st.subheader("Key Metrics")
    c1, c2, c3, c4 = st.columns(4)
    kpi_card(c1, "Total Transactions", f"{summary['total_transactions']:,}")
    kpi_card(c2, "Total Spend", f"${summary['total_spend']:,.2f}")
    kpi_card(c3, "Total Income", f"${summary['total_income']:,.2f}")
    kpi_card(c4, "Avg Transaction", f"${summary['avg_transaction']:,.2f}")

    st.markdown("---")

    col_pie, col_table = st.columns([1.2, 1])

    with col_pie:
        st.subheader("Category Breakdown")
        cat_data = summary.get("spend_by_category", {})
        if cat_data:
            pie_df = pd.DataFrame(list(cat_data.items()), columns=["Category", "Amount"])
            fig_pie = px.pie(
                pie_df, names="Category", values="Amount",
                color="Category",
                color_discrete_map=CATEGORY_COLORS,
                hole=0.35,
                height=420,
            )
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            fig_pie.update_layout(showlegend=True, margin=dict(t=20, b=20))
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_table:
        st.subheader("Spend by Category")
        cat_df = pd.DataFrame(list(cat_data.items()), columns=["Category", "Total ($)"]).sort_values("Total ($)", ascending=False)
        cat_df["Total ($)"] = cat_df["Total ($)"].map("${:,.2f}".format)
        st.dataframe(cat_df, use_container_width=True, hide_index=True, height=420)

    st.markdown("---")
    st.subheader("Monthly Debit vs Credit")
    monthly = summary.get("monthly_totals", [])
    if monthly:
        m_df = pd.DataFrame(monthly)
        fig_grouped = go.Figure()
        fig_grouped.add_trace(go.Bar(name="Debit", x=m_df["month"], y=m_df["debit"], marker_color="#FF6B6B"))
        fig_grouped.add_trace(go.Bar(name="Credit", x=m_df["month"], y=m_df["credit"], marker_color="#98FB98"))
        fig_grouped.update_layout(
            barmode="group",
            xaxis_title="Month",
            yaxis_title="Amount ($)",
            margin=dict(t=20, b=20),
            height=350,
        )
        st.plotly_chart(fig_grouped, use_container_width=True)
    else:
        st.info("No monthly data available.")
