"""
app.py
------
Wide-layout Streamlit research dashboard for StockAI.
Wired directly to `stock_agent.py` and `ingest_books.py`.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ingest_books import (
    DEFAULT_BOOKS_DIR,
    DEFAULT_DB_DIR,
    ingest_pdf_file,
    list_indexed_sources,
)
from stock_agent import (
    DEFAULT_MEMORY_DB,
    HUMAN_IN_THE_LOOP_DISCLAIMER,
    add_indicator_columns,
    analyze_stock,
    decision_verdict_label,
    fetch_price_history,
    format_market_cap,
    get_memory_logs,
    normalize_ticker,
    parse_first_price,
    search_stocks,
)

HORIZON_OPTIONS = [
    "1-4 weeks (Swing)",
    "3-6 months (Position)",
    "1-2 years (Growth)",
    "3-5+ years (Long-Term)",
]

LOOKBACK_DAYS = {
    "3mo": 63,
    "6mo": 126,
    "1y": 252,
    "2y": 504,
}

DECISION_COLORS = {
    "STRONG BUY": "#10b981",
    "BUY": "#22c55e",
    "HOLD": "#f59e0b",
    "AVOID": "#f97316",
    "SELL": "#ef4444",
}

STANCE_COLORS = {
    "BULLISH": "#10b981",
    "NEUTRAL": "#f59e0b",
    "BEARISH": "#ef4444",
}

st.set_page_config(
    page_title="StockAI Research Terminal",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #e2e8f0;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111827 0%, #0f172a 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.35rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        color: #94a3b8;
        font-size: 0.8rem;
        margin-top: 4px;
    }
    .persona-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .stance-pill {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .memory-banner {
        background: #0f172a;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        margin-bottom: 14px;
        color: #cbd5e1;
        font-size: 0.92rem;
    }
    .disclaimer-bar {
        background: rgba(245, 158, 11, 0.1);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 8px;
        padding: 8px 14px;
        color: #fcd34d;
        font-size: 0.82rem;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fmt(val, suffix: str = "", prefix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{prefix}{val}{suffix}"


def _build_3row_chart(
    ticker: str,
    lookback: str,
    stop_loss_val: float | None = None,
    target_val: float | None = None,
    currency_sym: str = "",
) -> go.Figure:
    """Build interactive 3-row Plotly chart (Candles+SMAs, Volume, RSI-14)."""
    # Fetch 2y so SMA-200 is populated even on 3mo / 6mo lookbacks.
    fetch_period = "2y" if lookback in ("3mo", "6mo", "1y") else "5y"
    try:
        df_full = fetch_price_history(ticker, period=fetch_period)
    except Exception:
        df_full = fetch_price_history(ticker, period="1y")

    df_ind = add_indicator_columns(df_full)
    days = LOOKBACK_DAYS.get(lookback, 252)
    df = df_ind.tail(days)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.58, 0.20, 0.22],
        subplot_titles=(
            f"{ticker} Price & Moving Averages ({lookback})",
            "Volume",
            "RSI-14 (Wilder)",
        ),
    )

    # Row 1: Candlesticks + SMAs
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Price",
            increasing_line_color="#10b981",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    for col_name, label, color in [
        ("SMA_20", "SMA 20", "#38bdf8"),
        ("SMA_50", "SMA 50", "#f59e0b"),
        ("SMA_200", "SMA 200", "#a78bfa"),
    ]:
        if col_name in df.columns and df[col_name].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[col_name],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.6),
                ),
                row=1,
                col=1,
            )

    if stop_loss_val is not None:
        fig.add_hline(
            y=stop_loss_val,
            line_dash="dash",
            line_color="#ef4444",
            line_width=1.6,
            annotation_text=f"Stop-Loss {currency_sym}{stop_loss_val:,.2f}",
            annotation_position="bottom right",
            annotation_font_color="#fca5a5",
            row=1,
            col=1,
        )

    if target_val is not None:
        fig.add_hline(
            y=target_val,
            line_dash="dash",
            line_color="#10b981",
            line_width=1.6,
            annotation_text=f"Target {currency_sym}{target_val:,.2f}",
            annotation_position="top right",
            annotation_font_color="#6ee7b7",
            row=1,
            col=1,
        )

    # Row 2: Volume bars
    vol_colors = [
        "rgba(16, 185, 129, 0.7)" if c >= o else "rgba(239, 68, 68, 0.7)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    # Row 3: RSI-14 with dotted 30/70 thresholds
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI_14"],
            mode="lines",
            name="RSI-14",
            line=dict(color="#60a5fa", width=1.8),
            showlegend=False,
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dot", line_color="#ef4444", line_width=1.2, row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#10b981", line_width=1.2, row=3, col=1)

    fig.update_yaxes(title_text=f"Price ({currency_sym or ''})", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0f172a",
        height=740,
        margin=dict(l=40, r=25, t=45, b=30),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig


def _build_persona_bar_chart(personas: list[dict]) -> go.Figure:
    """Horizontal Plotly bar chart of isolated persona conviction scores (1-10)."""
    labels = [p["persona"] for p in personas][::-1]
    scores = [p["conviction_score"] for p in personas][::-1]
    stances = [p["stance"] for p in personas][::-1]
    colors = [STANCE_COLORS.get(s, "#64748b") for s in stances]
    texts = [f"{sc}/10 · {st_label}" for sc, st_label in zip(scores, stances)]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="auto",
            textfont=dict(color="#f8fafc", size=12),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0f172a",
        height=290,
        margin=dict(l=20, r=20, t=20, b=30),
        xaxis=dict(title="Conviction Score (1–10)", range=[0, 10.8], dtick=2),
        yaxis=dict(title=""),
    )
    return fig


def _default_api_key() -> str:
    env_key = os.getenv("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


@st.cache_data(ttl=300, show_spinner=False)
def _cached_stock_search(query: str) -> list[dict]:
    return search_stocks(query, max_results=8)


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## 📊 StockAI Controls")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=_default_api_key(),
        type="password",
        help="Uses gemini-2.5-flash with live Google Search grounding. Set GEMINI_API_KEY in Streamlit Secrets or paste here.",
    )
    lookback_choice = st.selectbox(
        "Chart Lookback",
        options=["3mo", "6mo", "1y", "2y"],
        index=2,
    )

    st.divider()
    st.markdown("### 📚 Knowledge Base (ChromaDB)")
    uploaded_pdfs = st.file_uploader(
        "Upload Investing Book PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Extracted & chunked (1,000w / 150w overlap) into ./book_knowledge_db.",
    )
    if uploaded_pdfs and st.button("Index Uploaded PDFs", use_container_width=True):
        DEFAULT_BOOKS_DIR.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_pdfs:
            safe_name = Path(uf.name).name
            dest = DEFAULT_BOOKS_DIR / safe_name
            dest.write_bytes(uf.getvalue())
            res = ingest_pdf_file(pdf_path=dest, db_dir=DEFAULT_DB_DIR)
            if res["status"] == "indexed":
                st.success(f"{res['file']}: {res['message']}")
            elif res["status"] == "skipped":
                st.info(f"{res['file']}: {res['message']}")
            else:
                st.warning(f"{res['file']}: {res['message']}")

    with st.expander("Indexed Sources", expanded=False):
        try:
            for item in list_indexed_sources(db_dir=DEFAULT_DB_DIR):
                tag = "CORE" if item["kind"] == "core_framework" else "PDF"
                st.caption(f"**[{tag}]** {item['source']} ({item['chunks']} chunk(s))")
        except Exception as exc:
            st.caption(f"Could not read ChromaDB: {exc}")


# ---------------------------------------------------------------------------
# Main Header, Share Search Bar & Execution
# ---------------------------------------------------------------------------

st.title("StockAI Multi-Persona Research Terminal")
st.markdown(
    f'<div class="disclaimer-bar">⚠️ {HUMAN_IN_THE_LOOP_DISCLAIMER}</div>',
    unsafe_allow_html=True,
)

if "latest_result" not in st.session_state:
    st.session_state["latest_result"] = None

search_col, horizon_col, btn_col = st.columns([3.2, 1.5, 1.3], vertical_alignment="bottom")
with search_col:
    search_query = st.text_input(
        "🔍 Search Share Name or Ticker (US & India NSE/BSE)",
        value="Apple",
        placeholder="Type e.g. Reliance, Tata Motors, HDFC Bank, Infosys, Apple, Nvidia...",
    )
with horizon_col:
    horizon_choice = st.selectbox(
        "Investment Horizon",
        options=HORIZON_OPTIONS,
        index=1,
    )

matches: list[dict] = []
ticker_input = ""
if search_query.strip():
    with st.spinner("Searching matching shares..."):
        matches = _cached_stock_search(search_query.strip())

if matches:
    match_options = [m["symbol"] for m in matches]
    ticker_input = st.selectbox(
        "Select Matching Share",
        options=match_options,
        index=0,
        format_func=lambda sym: next(
            f"{m['symbol']} — {m['name']} ({m['exchange'] or m['quote_type']})"
            for m in matches
            if m["symbol"] == sym
        ),
    )
elif search_query.strip():
    ticker_input = search_query.strip().upper()
    st.caption(f"No autocomplete matches found — will try direct ticker `{ticker_input}`.")

with btn_col:
    run_btn = st.button(
        "🚀 Should I Invest?",
        type="primary",
        use_container_width=True,
        disabled=not bool(ticker_input.strip()),
    )

if run_btn:
    if not ticker_input.strip():
        st.error("Please search and select a share first (e.g., Reliance, Apple, or TCS.NS).")
    elif not api_key_input.strip():
        st.error(
            "Please add your Gemini API Key in Streamlit Secrets (`GEMINI_API_KEY`) "
            "or paste it in the left sidebar."
        )
    else:
        status_box = st.status(
            f"Running full council analysis for {normalize_ticker(ticker_input)}...",
            expanded=True,
        )
        try:
            payload = analyze_stock(
                ticker=ticker_input,
                horizon=horizon_choice,
                api_key=api_key_input.strip(),
                books_db_dir=DEFAULT_DB_DIR,
                memory_db_path=DEFAULT_MEMORY_DB,
                progress_callback=lambda msg: status_box.write(f"• {msg}"),
            )
            st.session_state["latest_result"] = payload
            status_box.update(
                label=f"Analysis complete for {payload['recommendation']['ticker']} (Memory #{payload.get('memory_id')})",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            status_box.update(label="Analysis failed", state="error", expanded=True)
            st.error(f"Error: {exc}")

result = st.session_state.get("latest_result")

# ---------------------------------------------------------------------------
# Top KPI Banner & 3-Row Chart
# ---------------------------------------------------------------------------

if result:
    rec = result["recommendation"]
    metrics = result["metrics"]
    fund = metrics["fundamentals"]
    tech = metrics["technicals"]
    sym = fund.get("currency_symbol") or ""
    dec_color = DECISION_COLORS.get(rec["decision"], "#94a3b8")
    verdict_text = decision_verdict_label(rec["decision"])

    st.markdown(f"### {fund.get('company_name') or rec['ticker']}  `{rec['ticker']}`")
    st.markdown(
        f"""
        <div style="background:{dec_color}18;border:1px solid {dec_color}66;border-left:6px solid {dec_color};
                    border-radius:12px;padding:12px 16px;margin-bottom:14px;">
            <span style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.06em;color:#cbd5e1;">
                Research Verdict for {rec['time_horizon']}
            </span>
            <div style="font-size:1.2rem;font-weight:800;color:{dec_color};margin-top:2px;">
                {rec['decision']} — {verdict_text}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(5)
    with cols[0]:
        chg = tech.get("day_change_pct")
        chg_txt = f"{chg:+.2f}% today" if chg is not None else "1D change N/A"
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Current Price</div>'
            f'<div class="kpi-value">{_fmt(tech.get("current_price"), prefix=sym)}</div>'
            f'<div class="kpi-sub">{chg_txt} · {tech.get("as_of_date") or ""}</div></div>',
            unsafe_allow_html=True,
        )
    with cols[1]:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Decision</div>'
            f'<div class="kpi-value" style="color:{dec_color};">{rec["decision"]}</div>'
            f'<div class="kpi-sub">Confidence: {rec["confidence_score"]}/100</div></div>',
            unsafe_allow_html=True,
        )
    with cols[2]:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Entry Zone</div>'
            f'<div class="kpi-value" style="font-size:1.1rem;">{rec["entry_zone"]}</div>'
            f'<div class="kpi-sub">Horizon: {rec["time_horizon"]}</div></div>',
            unsafe_allow_html=True,
        )
    with cols[3]:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Stop-Loss (ATR Anchored)</div>'
            f'<div class="kpi-value" style="font-size:1.1rem;color:#fca5a5;">{rec["stop_loss"]}</div>'
            f'<div class="kpi-sub">ATR-14: {_fmt(tech.get("atr_14"), prefix=sym)}</div></div>',
            unsafe_allow_html=True,
        )
    with cols[4]:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Target Price</div>'
            f'<div class="kpi-value" style="font-size:1.1rem;color:#6ee7b7;">{rec["target_price"]}</div>'
            f'<div class="kpi-sub">Memory Log #{result.get("memory_id")}</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        f'<div class="memory-banner"><strong>🧠 Memory Critique (Last 3 Calls):</strong> '
        f'{rec["review_of_previous_analysis"]}</div>',
        unsafe_allow_html=True,
    )

    stop_num = parse_first_price(rec["stop_loss"])
    target_num = parse_first_price(rec["target_price"])
    chart_fig = _build_3row_chart(
        ticker=rec["ticker"],
        lookback=lookback_choice,
        stop_loss_val=stop_num,
        target_val=target_num,
        currency_sym=sym,
    )
    st.plotly_chart(chart_fig, use_container_width=True)
else:
    st.info(
        "Type a company/share name above (e.g. `Reliance`, `Tata Motors`, `Infosys`, `Apple`, `Nvidia`), "
        "select the matching share, and click **Should I Invest?** to run deterministic market math, "
        "ChromaDB rule retrieval, live Google Search grounding, and the 4-persona council debate."
    )
    if ticker_input.strip():
        try:
            preview_symbol = normalize_ticker(ticker_input)
            preview_fig = _build_3row_chart(
                ticker=preview_symbol,
                lookback=lookback_choice,
            )
            st.plotly_chart(preview_fig, use_container_width=True)
        except Exception as exc:
            st.caption(f"Chart preview unavailable for '{ticker_input}': {exc}")

# ---------------------------------------------------------------------------
# Three Research Tabs
# ---------------------------------------------------------------------------

tab_council, tab_web, tab_memory = st.tabs(
    [
        "⚖️ Analyst Persona Scores & Synthesis",
        "🌐 Live Web & Fundamentals",
        "🗂️ Historical Memory Logs",
    ]
)

with tab_council:
    if not result:
        st.caption("Run an analysis to view isolated persona scores, debate cards, and synthesis.")
    else:
        rec = result["recommendation"]
        personas = rec["persona_breakdown"]

        st.subheader("Persona Conviction Scores")
        st.plotly_chart(_build_persona_bar_chart(personas), use_container_width=True)

        st.subheader("Independent Council Debates")
        card_cols = st.columns(2)
        for idx, pv in enumerate(personas):
            with card_cols[idx % 2]:
                color = STANCE_COLORS.get(pv["stance"], "#64748b")
                score_pct = int(pv["conviction_score"]) * 10
                st.markdown(
                    f"""
                    <div class="persona-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                            <span style="font-size:1.05rem;font-weight:700;color:#f8fafc;">{pv['persona']}</span>
                            <span class="stance-pill" style="background:{color}22;color:{color};border:1px solid {color}66;">
                                {pv['stance']} · {pv['conviction_score']}/10
                            </span>
                        </div>
                        <div style="color:#94a3b8;font-size:0.82rem;margin-bottom:8px;">
                            <em>{pv['framework_applied']}</em>
                        </div>
                        <div style="background:#1e293b;border-radius:999px;height:7px;overflow:hidden;margin-bottom:10px;">
                            <div style="background:{color};width:{score_pct}%;height:100%;"></div>
                        </div>
                        <div style="color:#e2e8f0;font-size:0.9rem;line-height:1.45;">
                            {pv['thesis']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"{pv['persona']} — Evidence & Concerns", expanded=False):
                    if pv.get("key_evidence"):
                        st.markdown("**Verified Evidence:**")
                        for ev in pv["key_evidence"]:
                            st.markdown(f"- {ev}")
                    if pv.get("concerns"):
                        st.markdown("**Concerns / Missing Data:**")
                        for cn in pv["concerns"]:
                            st.markdown(f"- {cn}")

        syn_col, risk_col = st.columns([3, 2])
        with syn_col:
            st.subheader("Lead Analyst Synthesis")
            st.write(rec["synthesis_rationale"])
        with risk_col:
            st.subheader("Key Downside Risks")
            for risk in rec.get("key_risks") or []:
                st.markdown(f"- ⚠️ {risk}")

with tab_web:
    if not result:
        st.caption("Run an analysis to inspect verified fundamentals, technicals, live web grounding, and book rules.")
    else:
        fund = result["metrics"]["fundamentals"]
        tech = result["metrics"]["technicals"]
        sym = fund.get("currency_symbol") or ""
        news = result.get("news") or {}

        left_tbl, right_tbl = st.columns(2)
        with left_tbl:
            st.subheader("Verified Fundamentals (yfinance)")
            fund_rows = [
                ("Company", fund.get("company_name") or "N/A"),
                ("Sector", fund.get("sector") or "N/A"),
                ("Industry", fund.get("industry") or "N/A"),
                ("Currency", fund.get("currency") or "N/A"),
                ("Market Cap", format_market_cap(fund.get("market_cap"), fund.get("currency"))),
                ("Trailing P/E", _fmt(fund.get("trailing_pe"))),
                ("Forward P/E", _fmt(fund.get("forward_pe"))),
                ("PEG Ratio", _fmt(fund.get("peg_ratio"))),
                ("Price / Book", _fmt(fund.get("price_to_book"))),
                ("ROE", _fmt(fund.get("roe_pct"), "%")),
                ("Debt / Equity", f"{fund['debt_to_equity_ratio']}x ({fund['debt_to_equity_pct']}%)" if fund.get("debt_to_equity_ratio") is not None else "N/A"),
                ("Current Ratio", _fmt(fund.get("current_ratio"))),
                ("Revenue Growth (YoY)", _fmt(fund.get("revenue_growth_pct"), "%")),
                ("Earnings Growth (YoY)", _fmt(fund.get("earnings_growth_pct"), "%")),
                ("Profit Margin", _fmt(fund.get("profit_margin_pct"), "%")),
            ]
            st.dataframe(
                pd.DataFrame(fund_rows, columns=["Metric", "Value"]),
                use_container_width=True,
                hide_index=True,
            )

        with right_tbl:
            st.subheader("Deterministic Technical Indicators")
            tech_rows = [
                ("As-of Date", tech.get("as_of_date") or "N/A"),
                ("Close Price", _fmt(tech.get("current_price"), prefix=sym)),
                ("SMA 20", _fmt(tech.get("sma_20"), prefix=sym)),
                ("SMA 50", _fmt(tech.get("sma_50"), prefix=sym)),
                ("SMA 150", _fmt(tech.get("sma_150"), prefix=sym)),
                ("SMA 200", _fmt(tech.get("sma_200"), prefix=sym)),
                ("SMA 200 20d Slope", _fmt(tech.get("sma_200_20d_slope_pct"), "%")),
                ("Wilder RSI-14", _fmt(tech.get("rsi_14"))),
                ("MACD (12,26,9)", _fmt(tech.get("macd"))),
                ("MACD Signal", _fmt(tech.get("macd_signal"))),
                ("MACD Histogram", _fmt(tech.get("macd_histogram"))),
                ("ATR-14", _fmt(tech.get("atr_14"), prefix=sym)),
                ("ATR-14 % of Price", _fmt(tech.get("atr_14_pct"), "%")),
                ("52-Week High", _fmt(tech.get("high_52w"), prefix=sym)),
                ("52-Week Low", _fmt(tech.get("low_52w"), prefix=sym)),
                ("% from 52W High", _fmt(tech.get("pct_from_52w_high"), "%")),
                ("20d Relative Volume", _fmt(tech.get("relative_volume_20d"), "x")),
                ("50d Relative Volume", _fmt(tech.get("relative_volume_50d"), "x")),
            ]
            st.dataframe(
                pd.DataFrame(tech_rows, columns=["Indicator", "Value"]),
                use_container_width=True,
                hide_index=True,
            )

        st.subheader("Live Google Search Grounding Summary")
        st.markdown(news.get("summary") or "No summary returned.")
        sources = news.get("sources") or []
        if sources:
            st.markdown("**Cited Web Sources:**")
            for src in sources:
                st.markdown(f"- [{src['title']}]({src['url']})")

        st.subheader("Retrieved Investing Book Rules (ChromaDB Top 5)")
        for idx, rule in enumerate(result.get("book_rules") or [], start=1):
            dist_str = f" · distance: {rule['distance']}" if rule.get("distance") is not None else ""
            with st.expander(
                f"#{idx} — {rule['source']} ({rule['author']}){dist_str}",
                expanded=(idx == 1),
            ):
                st.caption(f"Framework: {rule.get('framework') or 'N/A'}")
                st.write(rule["content"])

with tab_memory:
    st.subheader("SQLite Historical Memory Logs (`stock_memory.db`)")
    filter_ticker = st.text_input(
        "Filter by Ticker (leave blank for all)",
        value="",
        key="memory_filter_ticker",
    )
    logs = get_memory_logs(limit=100, ticker=filter_ticker or None, db_path=DEFAULT_MEMORY_DB)
    if not logs:
        st.info("No historical analyses found yet.")
    else:
        display_rows = [
            {
                "id": row["id"],
                "ticker": row["ticker"],
                "analyzed_at": row["analyzed_at"],
                "price_at_analysis": row["price_at_analysis"],
                "decision": row["decision"],
                "confidence": row["confidence_score"],
                "horizon": row["time_horizon"],
                "entry_zone": row["entry_zone"],
                "stop_loss": row["stop_loss"],
                "target_price": row["target_price"],
            }
            for row in logs
        ]
        st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

        selected_id = st.selectbox(
            "Inspect Analysis Record",
            options=[row["id"] for row in logs],
            format_func=lambda rid: next(
                f"#{r['id']} · {r['ticker']} · {r['decision']} ({r['confidence_score']}/100) · {r['analyzed_at']}"
                for r in logs
                if r["id"] == rid
            ),
        )
        chosen = next(r for r in logs if r["id"] == selected_id)
        st.markdown("**Synthesis Rationale:**")
        st.write(chosen.get("synthesis_rationale") or "")
        with st.expander("Raw JSON Payload", expanded=False):
            try:
                parsed_json = json.loads(chosen.get("full_payload") or "{}")
                st.json(parsed_json)
            except Exception:
                st.code(chosen.get("full_payload") or "{}")
