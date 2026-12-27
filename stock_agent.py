"""
stock_agent.py
--------------
Core end-to-end AI stock research engine separating deterministic Python
market math from isolated multi-persona LLM reasoning.

Supports US equities (e.g., AAPL, NVDA, MSFT) and Indian NSE/BSE equities
(e.g., RELIANCE.NS, TCS.NS, HDFCBANK.BO).

All recommendations are strictly human-in-the-loop for research and paper
trading — never autonomous trade execution.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from ingest_books import DEFAULT_DB_DIR, query_book_rules

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MEMORY_DB = BASE_DIR / "stock_memory.db"
MODEL_NAME = "gemini-2.5-flash"

DecisionType = Literal["STRONG BUY", "BUY", "HOLD", "AVOID", "SELL"]
StanceType = Literal["BULLISH", "NEUTRAL", "BEARISH"]

HUMAN_IN_THE_LOOP_DISCLAIMER = (
    "Research & paper-trading only. Not financial advice or autonomous trade execution. "
    "Verify all figures against official filings before making any decision."
)


# ---------------------------------------------------------------------------
# Strict Pydantic schemas
# ---------------------------------------------------------------------------


class PersonaView(BaseModel):
    persona: str = Field(description="Analyst persona name.")
    stance: StanceType = Field(description="BULLISH, NEUTRAL, or BEARISH.")
    conviction_score: int = Field(ge=1, le=10, description="Conviction score from 1 to 10.")
    framework_applied: str = Field(description="Core investing book/framework applied.")
    thesis: str = Field(description="Independent analytical thesis citing verified metrics.")
    key_evidence: list[str] = Field(
        default_factory=list,
        description="Bullet points citing only verified metrics, book rules, or grounded news.",
    )
    concerns: list[str] = Field(
        default_factory=list,
        description="Key uncertainties, missing data points, or counter-arguments.",
    )


class StockRecommendation(BaseModel):
    ticker: str = Field(description="Normalized ticker symbol.")
    decision: DecisionType = Field(
        description="One of: STRONG BUY, BUY, HOLD, AVOID, SELL."
    )
    confidence_score: int = Field(ge=1, le=100, description="Overall confidence from 1 to 100.")
    time_horizon: str = Field(description="Investment horizon calibrated for this call.")
    review_of_previous_analysis: str = Field(
        description="Objective audit of the last 3 stored calls and actual % price changes."
    )
    entry_zone: str = Field(
        description="Suggested research/paper-trade entry price range with currency symbol."
    )
    stop_loss: str = Field(
        description="Protective stop-loss anchored to 14-day ATR and moving-average support."
    )
    target_price: str = Field(
        description="Horizon-calibrated target price or range with currency symbol."
    )
    persona_breakdown: list[PersonaView] = Field(
        description="Independent views from Value, Growth/Momentum, Technical, and Risk personas."
    )
    synthesis_rationale: str = Field(
        description="Lead Analyst synthesis reconciling conflicting persona views for the horizon."
    )
    key_risks: list[str] = Field(
        default_factory=list,
        description="Specific downside risks, thesis invalidators, and macro/regulatory exposures.",
    )


# ---------------------------------------------------------------------------
# Utility & formatting helpers
# ---------------------------------------------------------------------------


def normalize_ticker(ticker: str) -> str:
    """Normalize US or Indian (.NS / .BO) ticker strings."""
    cleaned = ticker.strip().upper()
    if not cleaned:
        raise ValueError("Ticker symbol cannot be empty.")
    return cleaned


def search_stocks(query: str, max_results: int = 8) -> list[dict[str, Any]]:
    """Search US and Indian (NSE/BSE) stocks by company name or ticker via Yahoo Finance."""
    q = (query or "").strip()
    if not q:
        return []

    raw_quotes: list[dict[str, Any]] = []
    # Primary: yfinance >= 0.2.50 built-in Search
    if hasattr(yf, "Search"):
        try:
            res = yf.Search(q, max_results=max(max_results * 2, 12))
            raw_quotes = list(getattr(res, "quotes", None) or [])
        except Exception as exc:
            logger.warning("yfinance Search failed for '%s': %s", q, exc)

    # Fallback: Yahoo Finance public search JSON endpoint
    if not raw_quotes:
        encoded = urllib.parse.quote(q)
        url = f"https://query2.finance.yahoo.com/v1/finance/search?q={encoded}&quotesCount=15&newsCount=0"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                raw_quotes = list(data.get("quotes") or [])
        except Exception as exc:
            logger.warning("Yahoo Finance fallback search failed for '%s': %s", q, exc)

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw_quotes:
        symbol = str(item.get("symbol") or "").strip().upper()
        if not symbol or symbol in seen:
            continue
        qtype = str(item.get("quoteType") or "").upper()
        if qtype and qtype not in ("EQUITY", "ETF"):
            continue
        name = (
            item.get("longname")
            or item.get("longName")
            or item.get("shortname")
            or item.get("shortName")
            or symbol
        )
        exchange = str(item.get("exchDisp") or item.get("exchange") or "")
        seen.add(symbol)
        results.append(
            {
                "symbol": symbol,
                "name": str(name),
                "exchange": exchange,
                "quote_type": qtype or "EQUITY",
                "sector": item.get("sector") or None,
            }
        )

    # Prioritize equities on NSE/BSE (.NS/.BO) and major US exchanges, keeping order otherwise
    def _rank(entry: dict[str, Any]) -> tuple[int, int]:
        sym = entry["symbol"]
        is_exact = 0 if sym == q.upper() else 1
        if sym.endswith(".NS") or sym.endswith(".BO") or ("." not in sym):
            market_rank = 0
        else:
            market_rank = 1
        return (is_exact, market_rank)

    results.sort(key=_rank)
    return results[:max_results]


def decision_verdict_label(decision: str) -> str:
    """Return a concise plain-English research verdict label for the UI."""
    mapping = {
        "STRONG BUY": "Favorable for Research / Paper-Trade Entry (Strong Buy Setup)",
        "BUY": "Constructive Risk/Reward — Worth Considering (Buy Setup)",
        "HOLD": "Wait / Hold — Mixed Signals or Fully Priced",
        "AVOID": "Cautious — Better to Avoid for Now",
        "SELL": "Weak Setup — Consider Reducing / Staying Out",
    }
    return mapping.get(decision.upper(), decision)


def currency_symbol(currency_code: str | None) -> str:
    mapping = {
        "USD": "$",
        "INR": "₹",
        "EUR": "€",
        "GBP": "£",
        "JPY": "¥",
        "HKD": "HK$",
        "CAD": "CA$",
        "AUD": "A$",
    }
    if not currency_code:
        return ""
    return mapping.get(currency_code.upper(), f"{currency_code.upper()} ")


def _safe_float(value: Any, ndigits: int | None = None) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return round(num, ndigits) if ndigits is not None else num


def parse_first_price(text: str | None) -> float | None:
    """Extract the most likely price value from strings like '$185.40' or '2.0x ATR (₹2,840.50)'."""
    if not text:
        return None
    cleaned = str(text).replace(",", "")
    # Prefer an explicitly currency-prefixed price first (avoids grabbing '1.5x ATR' or '50-day').
    currency_match = re.search(
        r"(?:[$₹€£]|USD|INR|EUR|GBP)\s*(\d+(?:\.\d+)?)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if currency_match:
        return _safe_float(currency_match.group(1))
    # Fallback: first standalone number not followed by 'x', '%', '-day', or another digit/dot
    fallback = re.search(
        r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)(?![A-Za-z0-9.%-]|d\b)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if fallback:
        return _safe_float(fallback.group(1))
    return None


def format_market_cap(value: float | None, currency: str | None) -> str:
    if value is None:
        return "N/A"
    sym = currency_symbol(currency)
    if value >= 1e12:
        return f"{sym}{value / 1e12:.2f}T"
    if value >= 1e9:
        return f"{sym}{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{sym}{value / 1e6:.2f}M"
    return f"{sym}{value:,.0f}"


def _resolve_api_key(api_key: str | None = None) -> str:
    key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Set the GEMINI_API_KEY environment variable "
            "or pass your Gemini API key explicitly."
        )
    return key


def _json_safe(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy values to strict JSON-safe primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Deterministic market math (zero LLM involvement)
# ---------------------------------------------------------------------------


def fetch_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch daily OHLCV history from yfinance and return a clean single-level DataFrame."""
    symbol = normalize_ticker(ticker)
    hist = yf.Ticker(symbol).history(period=period, interval="1d", auto_adjust=False)
    if hist is None or hist.empty:
        raise ValueError(f"No historical price data returned by yfinance for '{symbol}'.")

    if isinstance(hist.columns, pd.MultiIndex):
        hist.columns = [col[0] for col in hist.columns]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in hist.columns]
    if missing:
        raise ValueError(f"Missing OHLCV columns {missing} for '{symbol}'.")

    df = hist[required].copy()
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    if df.empty:
        raise ValueError(f"All OHLCV rows were empty/NaN for '{symbol}'.")
    return df


def add_indicator_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Append deterministic technical indicator columns to a daily OHLCV DataFrame."""
    out = df.copy()
    close = out["Close"].astype(float)
    high = out["High"].astype(float)
    low = out["Low"].astype(float)
    volume = out["Volume"].astype(float)

    # Simple Moving Averages
    out["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
    out["SMA_50"] = close.rolling(window=50, min_periods=50).mean()
    out["SMA_150"] = close.rolling(window=150, min_periods=150).mean()
    out["SMA_200"] = close.rolling(window=200, min_periods=200).mean()

    # 14-day Wilder RSI
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle edge cases: zero loss -> RSI 100, zero gain & zero loss -> RSI 50
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain > 0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0) & (avg_gain == 0)), 50.0)
    out["RSI_14"] = rsi

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # 14-day Wilder ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()

    # Volume averages
    out["VOL_SMA_20"] = volume.rolling(window=20, min_periods=1).mean()
    out["VOL_SMA_50"] = volume.rolling(window=50, min_periods=1).mean()

    return out


def compute_technical_summary(df_with_indicators: pd.DataFrame) -> dict[str, Any]:
    """Compute a deterministic snapshot dictionary from the indicator DataFrame."""
    df = df_with_indicators
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else last

    close_val = _safe_float(last["Close"], 2)
    prev_close = _safe_float(prev["Close"], 2)
    day_change_pct = (
        round(((close_val - prev_close) / prev_close) * 100.0, 2)
        if (close_val is not None and prev_close and prev_close != 0)
        else None
    )

    lookback_52w = df.tail(252)
    high_52w = _safe_float(lookback_52w["High"].max(), 2)
    low_52w = _safe_float(lookback_52w["Low"].min(), 2)
    pct_from_52w_high = (
        round(((close_val - high_52w) / high_52w) * 100.0, 2)
        if (close_val is not None and high_52w and high_52w != 0)
        else None
    )
    pct_above_52w_low = (
        round(((close_val - low_52w) / low_52w) * 100.0, 2)
        if (close_val is not None and low_52w and low_52w != 0)
        else None
    )

    vol_last = _safe_float(last["Volume"], 0)
    vol_sma20 = _safe_float(last["VOL_SMA_20"], 0)
    vol_sma50 = _safe_float(last["VOL_SMA_50"], 0)
    rel_vol_20 = (
        round(vol_last / vol_sma20, 2)
        if (vol_last is not None and vol_sma20 and vol_sma20 > 0)
        else None
    )
    rel_vol_50 = (
        round(vol_last / vol_sma50, 2)
        if (vol_last is not None and vol_sma50 and vol_sma50 > 0)
        else None
    )

    sma_20 = _safe_float(last["SMA_20"], 2)
    sma_50 = _safe_float(last["SMA_50"], 2)
    sma_150 = _safe_float(last["SMA_150"], 2)
    sma_200 = _safe_float(last["SMA_200"], 2)

    sma_200_slope_pct = None
    if len(df) >= 220 and pd.notna(df["SMA_200"].iloc[-1]) and pd.notna(df["SMA_200"].iloc[-21]):
        prev_200 = float(df["SMA_200"].iloc[-21])
        cur_200 = float(df["SMA_200"].iloc[-1])
        if prev_200 != 0:
            sma_200_slope_pct = round(((cur_200 - prev_200) / prev_200) * 100.0, 2)

    atr_14 = _safe_float(last["ATR_14"], 2)
    atr_pct = (
        round((atr_14 / close_val) * 100.0, 2)
        if (atr_14 is not None and close_val and close_val > 0)
        else None
    )

    # Deterministic ATR-anchored stop-loss reference points (for Lead Analyst anchoring)
    atr_stop_1_5x = round(close_val - 1.5 * atr_14, 2) if (close_val and atr_14) else None
    atr_stop_2_0x = round(close_val - 2.0 * atr_14, 2) if (close_val and atr_14) else None
    oneil_7pct_stop = round(close_val * 0.93, 2) if close_val else None

    return {
        "as_of_date": df.index[-1].strftime("%Y-%m-%d"),
        "current_price": close_val,
        "previous_close": prev_close,
        "day_change_pct": day_change_pct,
        "sma_20": sma_20,
        "sma_50": sma_50,
        "sma_150": sma_150,
        "sma_200": sma_200,
        "sma_200_20d_slope_pct": sma_200_slope_pct,
        "price_vs_sma20_pct": (
            round(((close_val - sma_20) / sma_20) * 100.0, 2) if (close_val and sma_20) else None
        ),
        "price_vs_sma50_pct": (
            round(((close_val - sma_50) / sma_50) * 100.0, 2) if (close_val and sma_50) else None
        ),
        "price_vs_sma200_pct": (
            round(((close_val - sma_200) / sma_200) * 100.0, 2) if (close_val and sma_200) else None
        ),
        "rsi_14": _safe_float(last["RSI_14"], 2),
        "macd": _safe_float(last["MACD"], 4),
        "macd_signal": _safe_float(last["MACD_Signal"], 4),
        "macd_histogram": _safe_float(last["MACD_Hist"], 4),
        "macd_histogram_prev": _safe_float(prev["MACD_Hist"], 4),
        "atr_14": atr_14,
        "atr_14_pct": atr_pct,
        "atr_stop_1_5x_ref": atr_stop_1_5x,
        "atr_stop_2_0x_ref": atr_stop_2_0x,
        "oneil_7pct_stop_ref": oneil_7pct_stop,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "pct_from_52w_high": pct_from_52w_high,
        "pct_above_52w_low": pct_above_52w_low,
        "last_volume": vol_last,
        "avg_volume_20d": vol_sma20,
        "avg_volume_50d": vol_sma50,
        "relative_volume_20d": rel_vol_20,
        "relative_volume_50d": rel_vol_50,
    }


def fetch_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch verified fundamental data from yfinance. Missing values stay None (never invented)."""
    symbol = normalize_ticker(ticker)
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception as exc:
        logger.warning("Could not fetch yfinance info for %s: %s", symbol, exc)
        info = {}

    # yfinance reports debtToEquity as a percentage (e.g. 145.2 means 1.45x / 145.2%).
    raw_dte = _safe_float(info.get("debtToEquity"), 2)
    peg_raw = info.get("pegRatio")
    if peg_raw is None:
        peg_raw = info.get("trailingPegRatio")

    currency = info.get("currency")
    return {
        "ticker": symbol,
        "company_name": info.get("longName") or info.get("shortName") or symbol,
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "currency": currency,
        "currency_symbol": currency_symbol(currency),
        "market_cap": _safe_float(info.get("marketCap"), 0),
        "trailing_pe": _safe_float(info.get("trailingPE"), 2),
        "forward_pe": _safe_float(info.get("forwardPE"), 2),
        "peg_ratio": _safe_float(peg_raw, 2),
        "price_to_book": _safe_float(info.get("priceToBook"), 2),
        "roe_pct": (
            round(float(info["returnOnEquity"]) * 100.0, 2)
            if _safe_float(info.get("returnOnEquity")) is not None
            else None
        ),
        "debt_to_equity_pct": raw_dte,
        "debt_to_equity_ratio": round(raw_dte / 100.0, 2) if raw_dte is not None else None,
        "current_ratio": _safe_float(info.get("currentRatio"), 2),
        "revenue_growth_pct": (
            round(float(info["revenueGrowth"]) * 100.0, 2)
            if _safe_float(info.get("revenueGrowth")) is not None
            else None
        ),
        "earnings_growth_pct": (
            round(float(info["earningsGrowth"]) * 100.0, 2)
            if _safe_float(info.get("earningsGrowth")) is not None
            else None
        ),
        "profit_margin_pct": (
            round(float(info["profitMargins"]) * 100.0, 2)
            if _safe_float(info.get("profitMargins")) is not None
            else None
        ),
    }


def collect_market_snapshot(ticker: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch 1-year daily OHLCV + fundamentals and compute all deterministic indicators."""
    symbol = normalize_ticker(ticker)
    hist_1y = fetch_price_history(symbol, period="1y")
    df_ind = add_indicator_columns(hist_1y)
    technicals = compute_technical_summary(df_ind)
    fundamentals = fetch_fundamentals(symbol)

    snapshot = {
        "ticker": symbol,
        "fundamentals": fundamentals,
        "technicals": technicals,
    }
    return df_ind, snapshot


def build_mobile_chart_series(df_with_indicators: pd.DataFrame, days: int = 126) -> dict[str, Any]:
    """Return ~6-month daily series (dates, close, sma20, sma50) for Chart.js mobile views."""
    tail = df_with_indicators.tail(days)
    return {
        "dates": [idx.strftime("%Y-%m-%d") for idx in tail.index],
        "close": [_safe_float(v, 2) for v in tail["Close"].tolist()],
        "sma20": [_safe_float(v, 2) for v in tail["SMA_20"].tolist()],
        "sma50": [_safe_float(v, 2) for v in tail["SMA_50"].tolist()],
    }


# ---------------------------------------------------------------------------
# Persistent SQLite memory
# ---------------------------------------------------------------------------


def init_memory_db(db_path: str | Path = DEFAULT_MEMORY_DB) -> Path:
    """Create the SQLite database and `analyses` table if they do not exist."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                analyzed_at TEXT NOT NULL,
                price_at_analysis REAL,
                decision TEXT NOT NULL,
                confidence_score INTEGER NOT NULL,
                time_horizon TEXT NOT NULL,
                entry_zone TEXT,
                stop_loss TEXT,
                target_price TEXT,
                synthesis_rationale TEXT,
                full_payload TEXT
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_analyses_ticker_time "
            "ON analyses (ticker, analyzed_at DESC)"
        )
        conn.commit()
    return path


def get_previous_analyses(
    ticker: str,
    current_price: float | None = None,
    limit: int = 3,
    db_path: str | Path = DEFAULT_MEMORY_DB,
) -> list[dict[str, Any]]:
    """Retrieve the last `limit` analyses for `ticker` and compute % price change since each."""
    symbol = normalize_ticker(ticker)
    path = init_memory_db(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, ticker, analyzed_at, price_at_analysis, decision,
                   confidence_score, time_horizon, entry_zone, stop_loss,
                   target_price, synthesis_rationale
            FROM analyses
            WHERE ticker = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (symbol, limit),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        prior_price = _safe_float(item.get("price_at_analysis"))
        if current_price is not None and prior_price and prior_price > 0:
            item["price_change_pct"] = round(
                ((current_price - prior_price) / prior_price) * 100.0, 2
            )
        else:
            item["price_change_pct"] = None
        results.append(item)
    return results


def save_analysis(
    recommendation: StockRecommendation,
    price_at_analysis: float | None,
    full_payload: dict[str, Any],
    db_path: str | Path = DEFAULT_MEMORY_DB,
) -> int:
    """Persist a completed analysis run into SQLite and return the inserted row id."""
    path = init_memory_db(db_path)
    analyzed_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    payload_str = json.dumps(_json_safe(full_payload), ensure_ascii=False)

    with sqlite3.connect(str(path)) as conn:
        cur = conn.execute(
            """
            INSERT INTO analyses (
                ticker, analyzed_at, price_at_analysis, decision,
                confidence_score, time_horizon, entry_zone, stop_loss,
                target_price, synthesis_rationale, full_payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                recommendation.ticker,
                analyzed_at,
                price_at_analysis,
                recommendation.decision,
                recommendation.confidence_score,
                recommendation.time_horizon,
                recommendation.entry_zone,
                recommendation.stop_loss,
                recommendation.target_price,
                recommendation.synthesis_rationale,
                payload_str,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_memory_logs(
    limit: int = 30,
    ticker: str | None = None,
    db_path: str | Path = DEFAULT_MEMORY_DB,
) -> list[dict[str, Any]]:
    """Return the latest `limit` memory entries, optionally filtered by ticker."""
    path = init_memory_db(db_path)
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        if ticker and ticker.strip():
            symbol = normalize_ticker(ticker)
            rows = conn.execute(
                """
                SELECT * FROM analyses
                WHERE ticker = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (symbol, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM analyses
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Gemini Grounding & Multi-Persona Reasoning
# ---------------------------------------------------------------------------


def _extract_json_text(raw: str) -> str:
    """Strip accidental markdown code fences from a JSON response string."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _metrics_prompt_block(snapshot: dict[str, Any]) -> str:
    """Format verified Python-computed metrics cleanly, marking missing fields as N/A."""
    f = snapshot["fundamentals"]
    t = snapshot["technicals"]
    sym = f.get("currency_symbol") or ""

    def fmt(val: Any, suffix: str = "", prefix: str = "") -> str:
        return f"{prefix}{val}{suffix}" if val is not None else "N/A (Not Reported)"

    return "\n".join(
        [
            f"Ticker: {snapshot['ticker']}",
            f"Company: {f.get('company_name') or 'N/A'}",
            f"Sector / Industry: {f.get('sector') or 'N/A'} / {f.get('industry') or 'N/A'}",
            f"Currency: {f.get('currency') or 'N/A'}",
            f"As-of Date: {t.get('as_of_date') or 'N/A'}",
            f"Current Price: {fmt(t.get('current_price'), prefix=sym)} (1D: {fmt(t.get('day_change_pct'), '%')})",
            f"Market Cap: {format_market_cap(f.get('market_cap'), f.get('currency'))}",
            "",
            "--- Verified Fundamentals (yfinance) ---",
            f"Trailing P/E: {fmt(f.get('trailing_pe'))}",
            f"Forward P/E: {fmt(f.get('forward_pe'))}",
            f"PEG Ratio: {fmt(f.get('peg_ratio'))}",
            f"Price-to-Book (P/B): {fmt(f.get('price_to_book'))}",
            f"ROE: {fmt(f.get('roe_pct'), '%')}",
            f"Debt-to-Equity: {fmt(f.get('debt_to_equity_ratio'), 'x')} ({fmt(f.get('debt_to_equity_pct'), '%')})",
            f"Current Ratio: {fmt(f.get('current_ratio'))}",
            f"Revenue Growth (YoY): {fmt(f.get('revenue_growth_pct'), '%')}",
            f"Earnings Growth (YoY): {fmt(f.get('earnings_growth_pct'), '%')}",
            f"Profit Margin: {fmt(f.get('profit_margin_pct'), '%')}",
            "",
            "--- Verified Technical Indicators (1Y Daily OHLCV) ---",
            f"SMA 20: {fmt(t.get('sma_20'), prefix=sym)} (price vs SMA20: {fmt(t.get('price_vs_sma20_pct'), '%')})",
            f"SMA 50: {fmt(t.get('sma_50'), prefix=sym)} (price vs SMA50: {fmt(t.get('price_vs_sma50_pct'), '%')})",
            f"SMA 150: {fmt(t.get('sma_150'), prefix=sym)}",
            f"SMA 200: {fmt(t.get('sma_200'), prefix=sym)} (price vs SMA200: {fmt(t.get('price_vs_sma200_pct'), '%')}, 20d slope: {fmt(t.get('sma_200_20d_slope_pct'), '%')})",
            f"14-day Wilder RSI: {fmt(t.get('rsi_14'))}",
            f"MACD (12,26,9): {fmt(t.get('macd'))} | Signal: {fmt(t.get('macd_signal'))} | Histogram: {fmt(t.get('macd_histogram'))} (prev: {fmt(t.get('macd_histogram_prev'))})",
            f"14-day ATR: {fmt(t.get('atr_14'), prefix=sym)} ({fmt(t.get('atr_14_pct'), '%')} of price)",
            f"ATR Stop Refs: 1.5x ATR = {fmt(t.get('atr_stop_1_5x_ref'), prefix=sym)} | 2.0x ATR = {fmt(t.get('atr_stop_2_0x_ref'), prefix=sym)} | O'Neil -7% = {fmt(t.get('oneil_7pct_stop_ref'), prefix=sym)}",
            f"52-Week High: {fmt(t.get('high_52w'), prefix=sym)} | 52-Week Low: {fmt(t.get('low_52w'), prefix=sym)}",
            f"% from 52-Week High: {fmt(t.get('pct_from_52w_high'), '%')} | % above 52-Week Low: {fmt(t.get('pct_above_52w_low'), '%')}",
            f"Volume (last): {fmt(t.get('last_volume'))} | 20d RelVol: {fmt(t.get('relative_volume_20d'), 'x')} | 50d RelVol: {fmt(t.get('relative_volume_50d'), 'x')}",
        ]
    )


def _book_rules_prompt_block(book_rules: list[dict[str, Any]]) -> str:
    if not book_rules:
        return "No book rules retrieved."
    lines: list[str] = []
    for idx, rule in enumerate(book_rules, start=1):
        lines.append(
            f"[{idx}] {rule.get('source')} — {rule.get('author')} ({rule.get('framework')}):\n"
            f"{rule.get('content', '').strip()}"
        )
    return "\n\n".join(lines)


def _memory_prompt_block(previous_analyses: list[dict[str, Any]], sym: str) -> str:
    if not previous_analyses:
        return "No prior analyses exist in stock_memory.db for this ticker."
    lines: list[str] = []
    for idx, item in enumerate(previous_analyses, start=1):
        chg = item.get("price_change_pct")
        chg_str = f"{chg:+.2f}%" if chg is not None else "N/A"
        price = item.get("price_at_analysis")
        price_str = f"{sym}{price}" if price is not None else "N/A"
        lines.append(
            f"Prior #{idx} ({item.get('analyzed_at')}): "
            f"Decision={item.get('decision')} ({item.get('confidence_score')}/100), "
            f"Horizon={item.get('time_horizon')}, PriceAtCall={price_str}, "
            f"PriceChangeSinceCall={chg_str}, Entry={item.get('entry_zone')}, "
            f"Stop={item.get('stop_loss')}, Target={item.get('target_price')}. "
            f"Prior Thesis: {item.get('synthesis_rationale')}"
        )
    return "\n".join(lines)


def run_web_search_grounding(
    client: genai.Client,
    snapshot: dict[str, Any],
    horizon: str,
) -> dict[str, Any]:
    """Use Gemini 2.5 Flash with live Google Search grounding to collect fresh catalysts."""
    ticker = snapshot["ticker"]
    company = snapshot["fundamentals"].get("company_name") or ticker
    sector = snapshot["fundamentals"].get("sector") or ""
    market_hint = "India NSE/BSE" if ticker.endswith((".NS", ".BO")) else "US equity market"

    prompt = (
        f"Perform a concise, factual live news and catalyst research brief for {company} "
        f"({ticker}, {market_hint}, sector: {sector or 'N/A'}) relevant to an investment "
        f"horizon of '{horizon}'. Focus ONLY on verifiable recent items:\n"
        "1. Latest quarterly earnings results, revenue/EPS surprises, and guidance.\n"
        "2. Recent material company news, product launches, deals, or management changes.\n"
        "3. Recent analyst upgrades, downgrades, or price-target revisions.\n"
        "4. Regulatory, legal, tariff, or policy updates affecting the company.\n"
        "5. Sector catalysts and macro tailwinds/headwinds.\n"
        "Use bullet points with approximate dates where known. Do not invent facts or prices."
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                temperature=0.2,
            ),
        )
        summary_text = (response.text or "").strip()
        sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()

        candidates = getattr(response, "candidates", None) or []
        if candidates:
            gm = getattr(candidates[0], "grounding_metadata", None)
            chunks = getattr(gm, "grounding_chunks", None) or [] if gm else []
            for chunk in chunks:
                web = getattr(chunk, "web", None)
                if not web:
                    continue
                url = getattr(web, "uri", None) or ""
                title = getattr(web, "title", None) or url
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    sources.append({"title": str(title), "url": str(url)})

        if not summary_text:
            summary_text = "No grounded web summary returned for this ticker."
        return {"summary": summary_text, "sources": sources[:12]}
    except Exception as exc:
        logger.warning("Google Search grounding failed for %s: %s", ticker, exc)
        return {
            "summary": f"Live web grounding unavailable during this run ({exc}). Rely on verified metrics and book rules only.",
            "sources": [],
        }


PERSONA_SPECS: list[dict[str, str]] = [
    {
        "name": "Value Analyst",
        "framework": "Benjamin Graham (The Intelligent Investor) & Peter Lynch (GARP)",
        "system_prompt": (
            "You are the independent VALUE ANALYST. You strictly apply Benjamin Graham's "
            "margin of safety (conservative P/E, P/B, low debt-to-equity, current ratio > 1.5) "
            "and Peter Lynch's GARP discipline (PEG near or below 1.0, stock categorization, "
            "balance-sheet cash and durable profit margins). Be skeptical of hype and stretched "
            "multiples. Cite ONLY the verified numbers provided—never invent missing metrics. "
            "If a metric is N/A, state it explicitly as missing. You are strictly isolated "
            "and must NOT speculate on what other analysts think."
        ),
    },
    {
        "name": "Growth/Momentum Analyst",
        "framework": "William O'Neil (CAN SLIM) & Mark Minervini (Stage 2 Trend Template)",
        "system_prompt": (
            "You are the independent GROWTH/MOMENTUM ANALYST. You strictly apply William "
            "O'Neil's CAN SLIM (25%+ revenue/EPS growth, ROE >= 17%, volume-backed breakouts "
            "40–50%+ above average, strict 7–8% stop-loss rule) and Mark Minervini's Stage 2 "
            "Trend Template (price above rising 150- and 200-day SMAs, 50-day above 200-day, "
            "within 25% of 52-week high). Penalize Stage 4 laggards and decelerating growth. "
            "Cite ONLY the verified numbers provided—never invent missing metrics. You are "
            "strictly isolated and must NOT defer to Value or Risk opinions."
        ),
    },
    {
        "name": "Technical Analyst",
        "framework": "John J. Murphy (Technical Analysis of the Financial Markets)",
        "system_prompt": (
            "You are the independent TECHNICAL ANALYST. You strictly apply John J. Murphy's "
            "classical technical analysis: 20/50/200 SMA alignment & crossovers, Wilder RSI-14 "
            "extremes (>70 overbought, <30 oversold) and momentum context, MACD (12,26,9) "
            "histogram shifts relative to its previous bar and signal line, 14-day ATR "
            "volatility regime, and 20-day/50-day volume confirmation. Do not let P/E ratios "
            "bias pure price/volume structure. Cite ONLY verified numbers provided. You are "
            "strictly isolated from all other personas."
        ),
    },
    {
        "name": "Risk/Devil's Advocate",
        "framework": "Howard Marks (The Most Important Thing)",
        "system_prompt": (
            "You are the independent RISK / DEVIL'S ADVOCATE ANALYST. You strictly apply "
            "Howard Marks's second-level thinking and downside risk control. Ask what is "
            "already priced into consensus, where permanent capital loss could arise, what "
            "valuation compression, balance-sheet leverage, margin mean-reversion, regulatory "
            "shocks, or macro risks threaten the bull case, and whether volatility (ATR) and "
            "missing data warrant caution. Stress-test the optimistic narrative ruthlessly. "
            "Cite ONLY verified numbers and grounded news—never invent facts."
        ),
    },
]


def _run_single_persona(
    client: genai.Client,
    spec: dict[str, str],
    metrics_block: str,
    rules_block: str,
    news_summary: str,
    horizon: str,
) -> PersonaView:
    """Invoke one isolated analyst persona returning a strict PersonaView Pydantic object."""
    prompt = (
        f"Analyze this stock independently for the investment horizon: {horizon}.\n\n"
        f"{metrics_block}\n\n"
        f"--- Retrieved Book Rules (ChromaDB) ---\n{rules_block}\n\n"
        f"--- Live Google Search Grounding Brief ---\n{news_summary}\n\n"
        f"Return your strict JSON analysis as persona='{spec['name']}' applying "
        f"framework_applied='{spec['framework']}'. "
        "Give a conviction_score between 1 (very weak conviction) and 10 (very high conviction) "
        "for your chosen stance (BULLISH, NEUTRAL, or BEARISH). "
        "Every quantitative claim must match the verified numbers above."
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=spec["system_prompt"],
            response_mime_type="application/json",
            response_schema=PersonaView,
            temperature=0.35,
        ),
    )
    raw = _extract_json_text(response.text or "")
    view = PersonaView.model_validate_json(raw)
    # Guarantee canonical persona label and framework attribution
    view.persona = spec["name"]
    if not view.framework_applied.strip():
        view.framework_applied = spec["framework"]
    return view


def _run_lead_analyst(
    client: genai.Client,
    snapshot: dict[str, Any],
    horizon: str,
    metrics_block: str,
    rules_block: str,
    news_summary: str,
    memory_block: str,
    persona_views: list[PersonaView],
) -> StockRecommendation:
    """Synthesize the 4 isolated persona debates into a horizon-calibrated StockRecommendation."""
    personas_json = json.dumps([v.model_dump() for v in persona_views], indent=2)
    sym = snapshot["fundamentals"].get("currency_symbol") or ""
    t = snapshot["technicals"]

    system_instruction = (
        "You are the LEAD INVESTMENT RESEARCH ANALYST chairing a four-persona investment "
        "council (Value, Growth/Momentum, Technical, Risk/Devil's Advocate). "
        "Synthesize their conflicting book philosophies strictly calibrated to the requested "
        "investment horizon (short swing horizons weight Technical & Momentum more heavily; "
        "long-term horizons weight Value, GARP, balance sheet, and Risk more heavily). "
        "RULES:\n"
        "1. NEVER invent missing financial metrics; reference only verified inputs.\n"
        "2. Anchor `stop_loss` explicitly to the 14-day ATR reference levels and/or key "
        "moving-average support (SMA 20/50/200), formatted clearly with the stock's currency "
        f"symbol ('{sym}').\n"
        "3. Format `entry_zone` and `target_price` clearly with the currency symbol.\n"
        "4. Write an honest `review_of_previous_analysis` auditing the last 3 stored calls "
        "and actual % price changes (or noting this is the first analysis if none exist).\n"
        "5. Decision must be one of: STRONG BUY, BUY, HOLD, AVOID, SELL.\n"
        "6. Keep language strictly human-in-the-loop for research & paper trading—never "
        "suggest autonomous trade execution."
    )

    prompt = (
        f"Ticker: {snapshot['ticker']}\n"
        f"Investment Horizon: {horizon}\n"
        f"ATR-14 Reference: {sym}{t.get('atr_14')} | 1.5x ATR Stop Ref: {sym}{t.get('atr_stop_1_5x_ref')} "
        f"| 2.0x ATR Stop Ref: {sym}{t.get('atr_stop_2_0x_ref')} | O'Neil -7%: {sym}{t.get('oneil_7pct_stop_ref')}\n\n"
        f"{metrics_block}\n\n"
        f"--- SQLite Historical Memory (Last 3 Calls) ---\n{memory_block}\n\n"
        f"--- Retrieved Investing Book Rules (ChromaDB) ---\n{rules_block}\n\n"
        f"--- Live Google Search Grounding Brief ---\n{news_summary}\n\n"
        f"--- Independent Council Persona Debates ---\n{personas_json}\n\n"
        "Produce the final strict JSON StockRecommendation."
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=StockRecommendation,
            temperature=0.25,
        ),
    )
    raw = _extract_json_text(response.text or "")
    rec = StockRecommendation.model_validate_json(raw)

    # Preserve exact canonical values and the 4 isolated persona outputs unaltered
    rec.ticker = snapshot["ticker"]
    rec.time_horizon = horizon
    rec.persona_breakdown = persona_views
    return rec


def analyze_stock(
    ticker: str,
    horizon: str = "3-6 months",
    api_key: str | None = None,
    books_db_dir: str | Path = DEFAULT_DB_DIR,
    memory_db_path: str | Path = DEFAULT_MEMORY_DB,
    progress_callback=None,
) -> dict[str, Any]:
    """Run the full end-to-end research pipeline for a US or Indian ticker."""

    def notify(msg: str) -> None:
        logger.info(msg)
        if progress_callback:
            progress_callback(msg)

    key = _resolve_api_key(api_key)
    symbol = normalize_ticker(ticker)
    client = genai.Client(api_key=key)

    notify(f"Fetching 1-year OHLCV history & fundamentals for {symbol}...")
    df_ind, snapshot = collect_market_snapshot(symbol)
    current_price = snapshot["technicals"]["current_price"]
    sym = snapshot["fundamentals"].get("currency_symbol") or ""

    notify("Checking SQLite historical memory (last 3 calls)...")
    previous_analyses = get_previous_analyses(
        ticker=symbol,
        current_price=current_price,
        limit=3,
        db_path=memory_db_path,
    )

    notify("Retrieving top 5 investing book rules from ChromaDB...")
    rag_query = (
        f"{symbol} {snapshot['fundamentals'].get('sector') or ''} "
        f"horizon {horizon} P/E {snapshot['fundamentals'].get('trailing_pe')} "
        f"PEG {snapshot['fundamentals'].get('peg_ratio')} "
        f"debt to equity {snapshot['fundamentals'].get('debt_to_equity_ratio')} "
        f"RSI {snapshot['technicals'].get('rsi_14')} "
        f"52 week high {snapshot['technicals'].get('pct_from_52w_high')}% "
        f"SMA 200 trend template breakout stop loss risk control"
    )
    book_rules = query_book_rules(query_text=rag_query, n_results=5, db_dir=books_db_dir)

    notify("Running live Gemini Google Search grounding for news & catalysts...")
    news = run_web_search_grounding(client=client, snapshot=snapshot, horizon=horizon)

    metrics_block = _metrics_prompt_block(snapshot)
    rules_block = _book_rules_prompt_block(book_rules)
    memory_block = _memory_prompt_block(previous_analyses, sym)

    persona_views: list[PersonaView] = []
    for spec in PERSONA_SPECS:
        notify(f"Consulting isolated {spec['name']}...")
        view = _run_single_persona(
            client=client,
            spec=spec,
            metrics_block=metrics_block,
            rules_block=rules_block,
            news_summary=news["summary"],
            horizon=horizon,
        )
        persona_views.append(view)

    notify("Synthesizing final Lead Analyst recommendation...")
    recommendation = _run_lead_analyst(
        client=client,
        snapshot=snapshot,
        horizon=horizon,
        metrics_block=metrics_block,
        rules_block=rules_block,
        news_summary=news["summary"],
        memory_block=memory_block,
        persona_views=persona_views,
    )

    chart_6m = build_mobile_chart_series(df_ind, days=126)

    result_payload = _json_safe(
        {
            "recommendation": recommendation.model_dump(),
            "metrics": snapshot,
            "news": news,
            "book_rules": book_rules,
            "memory_context": previous_analyses,
            "chart": chart_6m,
            "disclaimer": HUMAN_IN_THE_LOOP_DISCLAIMER,
        }
    )

    notify("Saving analysis to SQLite stock_memory.db...")
    record_id = save_analysis(
        recommendation=recommendation,
        price_at_analysis=current_price,
        full_payload=result_payload,
        db_path=memory_db_path,
    )
    result_payload["memory_id"] = record_id
    return result_payload


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _print_cli_report(payload: dict[str, Any]) -> None:
    rec = payload["recommendation"]
    snap = payload["metrics"]
    sym = snap["fundamentals"].get("currency_symbol") or ""
    tech = snap["technicals"]

    print("\n" + "=" * 72)
    print(f"STOCK AI RESEARCH REPORT — {rec['ticker']} ({snap['fundamentals'].get('company_name')})")
    print("=" * 72)
    print(f"Decision        : {rec['decision']}  (Confidence: {rec['confidence_score']}/100)")
    print(f"Time Horizon    : {rec['time_horizon']}")
    print(f"Current Price   : {sym}{tech.get('current_price')} (as of {tech.get('as_of_date')})")
    print(f"Entry Zone      : {rec['entry_zone']}")
    print(f"Stop-Loss       : {rec['stop_loss']}")
    print(f"Target Price    : {rec['target_price']}")
    print(f"Memory Row ID   : #{payload.get('memory_id')}")
    print("\n--- Review of Previous Analyses ---")
    print(rec["review_of_previous_analysis"])
    print("\n--- Independent Analyst Council ---")
    for pv in rec["persona_breakdown"]:
        print(f"  [{pv['stance']:7s} | {pv['conviction_score']:2d}/10] {pv['persona']} — {pv['framework_applied']}")
        print(f"      {pv['thesis']}")
    print("\n--- Lead Analyst Synthesis ---")
    print(rec["synthesis_rationale"])
    print("\n--- Key Downside Risks ---")
    for risk in rec["key_risks"]:
        print(f"  • {risk}")
    print("\n--- Grounded News Sources ---")
    sources = payload.get("news", {}).get("sources") or []
    if sources:
        for src in sources[:6]:
            print(f"  - {src['title']}: {src['url']}")
    else:
        print("  (No web citations returned.)")
    print("\n" + "-" * 72)
    print(f"DISCLAIMER: {HUMAN_IN_THE_LOOP_DISCLAIMER}")
    print("-" * 72 + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="Run deterministic + multi-persona AI stock research (US & Indian .NS/.BO tickers)."
    )
    parser.add_argument("ticker", help="Stock ticker symbol (e.g., AAPL, NVDA, RELIANCE.NS, TCS.NS).")
    parser.add_argument(
        "--horizon",
        default="3-6 months",
        help='Investment horizon (default: "3-6 months").',
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Gemini API key (defaults to GEMINI_API_KEY env var).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw structured JSON output instead of formatted report.",
    )
    args = parser.parse_args()

    payload = analyze_stock(
        ticker=args.ticker,
        horizon=args.horizon,
        api_key=args.api_key,
    )
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        _print_cli_report(payload)


if __name__ == "__main__":
    main()
