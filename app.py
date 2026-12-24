"""
Web App Streamlit: Tối ưu hóa Danh mục Đầu tư & Chiến lược Bollinger Bands + ADX (HOSE 2020–2023)
Tái hiện trung thực và mở rộng tương tác từ notebook BTN5-BollingerBands-HOSE.
"""

from __future__ import annotations

import io
import itertools
import os
import tempfile
import time
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import linregress, t as student_t
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st

# ============================================================
# 1. CẤU HÌNH TRANG & GIAO DIỆN (LIGHT / DARK FRIENDLY)
# ============================================================
st.set_page_config(
    page_title="Bollinger Bands & Tối ưu Danh mục HOSE",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@700;800&display=swap');
    [data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label, .flow-step, .arch-box {
        font-family: 'Inter', system-ui, sans-serif;
    }
    [data-testid="stMain"] h1, [data-testid="stMain"] h3, [data-testid="stMetricValue"] {
        font-family: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif;
    }
    [data-testid="stMain"] h3 {
        border-left: 5px solid #0284c7;
        padding: 0.1rem 0 0.1rem 0.75rem;
        margin: 1.1rem 0 0.5rem 0;
        font-size: 1.4rem;
    }
    .arch {
        display: flex;
        align-items: stretch;
        gap: 0.35rem;
        margin: 0.4rem 0 0.5rem 0;
    }
    .arch-box {
        flex: 1;
        background: rgba(2, 132, 199, 0.08);
        border: 1.5px solid rgba(2, 132, 199, 0.45);
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        font-size: 0.88rem;
        line-height: 1.45;
    }
    .arch-box b {
        display: block;
        font-size: 0.98rem;
        margin-bottom: 0.2rem;
    }
    .arch-box.adx {
        background: rgba(220, 38, 38, 0.08);
        border-color: #dc2626;
    }
    .arch-arrow {
        align-self: center;
        color: #0284c7;
        font-size: 1.2rem;
    }
    .arch-exec {
        background: rgba(148, 163, 184, 0.10);
        border: 1px dashed rgba(148, 163, 184, 0.6);
        border-radius: 10px;
        padding: 0.6rem 0.9rem;
        font-size: 0.88rem;
        text-align: center;
    }
    @media (max-width: 900px) {
        .arch { flex-direction: column; }
        .arch-arrow { transform: rotate(90deg); }
    }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0b1120 0%, #1e3a8a 58%, #0284c7 100%);
        color: #f8fafc;
        padding: 1.5rem 1.8rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.96rem;
        color: #e2e8f0;
        line-height: 1.5;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.85rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ffffff;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-top: 3px solid #0284c7;
        border-radius: 12px;
        padding: 0.85rem 1rem;
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        font-size: 0.84rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.7rem;
        font-weight: 800;
    }
    .callout-card {
        background: rgba(14, 165, 233, 0.08);
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 0.9rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .callout-warn {
        background: rgba(245, 158, 11, 0.10);
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.90rem;
        line-height: 1.5;
    }
    .flow-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.65rem;
        margin: 0.75rem 0 1.2rem 0;
    }
    .flow-step {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    .flow-step b {
        display: block;
        color: #0284c7;
        margin-bottom: 0.15rem;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .flow-step.good {
        border-top: 3px solid #059669;
    }
    .flow-step.warn {
        border-top: 3px solid #d97706;
    }
    .callout-warn.adx {
        border-left-color: #dc2626;
        background: rgba(220, 38, 38, 0.06);
    }
    .flow-step.adx {
        border: 1.5px solid #dc2626;
        background: rgba(220, 38, 38, 0.06);
    }
    .flow-step.adx b {
        color: #dc2626;
    }
    [data-testid="stMetricDelta"] svg {
        display: none;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.5rem;
    }
    [data-testid="stTabs"] [role="tab"] {
        background: rgba(148, 163, 184, 0.14);
        border-radius: 10px;
        padding: 0.55rem 1rem;
        font-weight: 700;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        background: #0369a1;
    }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] p {
        color: #ffffff;
    }
    .small-note {
        font-size: 0.80rem;
        opacity: 0.78;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ============================================================
# 2. HẰNG SỐ MẶC ĐỊNH (ĐỒNG BỘ VỚI NOTEBOOK)
# ============================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_MIRROR_URLS = [
    (
        "GitHub raw",
        "https://raw.githubusercontent.com/t162003-lab/BTN5-BollingerBands-HOSE/"
        "main/data/HOSE_2020_2023.csv.gz",
    ),
    (
        "jsDelivr CDN",
        "https://cdn.jsdelivr.net/gh/t162003-lab/BTN5-BollingerBands-HOSE@"
        "main/data/HOSE_2020_2023.csv.gz",
    ),
    (
        "GitHub blob raw",
        "https://github.com/t162003-lab/BTN5-BollingerBands-HOSE/"
        "raw/main/data/HOSE_2020_2023.csv.gz",
    ),
]
TEMP_CACHE_FILE = os.path.join(tempfile.gettempdir(), "HOSE_2020_2023_btn5_cache.csv.gz")
LOCAL_CANDIDATES = [
    "HOSE_2020_2023.csv.gz",
    "HOSE_2020_2023.csv",
    os.path.join("data", "HOSE_2020_2023.csv.gz"),
    os.path.join("data", "HOSE_2020_2023.csv"),
    os.path.join(APP_DIR, "HOSE_2020_2023.csv.gz"),
    os.path.join(APP_DIR, "HOSE_2020_2023.csv"),
    os.path.join(APP_DIR, "data", "HOSE_2020_2023.csv.gz"),
    os.path.join(APP_DIR, "data", "HOSE_2020_2023.csv"),
    TEMP_CACHE_FILE,
]
EXPECTED_COLS = [
    "date", "ticker", "open", "high", "low", "close", "volume",
    "adj_open", "adj_high", "adj_low", "adj_close",
]
DATE_FORMAT_CANDIDATES = ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d")
INDEX_TICKERS = ("VNINDEX",)
BENCHMARK_TICKERS = ["ACB", "FPT", "VNM", "HPG", "SSI"]

DEFAULT_TRAIN = ("2020-04-03", "2021-12-31")
DEFAULT_VALID = ("2022-01-01", "2022-12-31")
DEFAULT_TEST = ("2023-01-01", "2023-12-31")
WFO_PORT_FOLDS = [
    ("2022-01-01", "2022-07-01", "2022-12-31"),
    ("2022-07-01", "2023-01-01", "2023-06-30"),
    ("2023-01-01", "2023-07-01", "2023-12-31"),
]

TRADING_DAYS = 252
RF_ANNUAL = 0.0
POSITION_SIZE = 0.9999
ADX_WINDOW = 14
FEE_LIST = [0.0, 0.001, 0.0015, 0.0025, 0.004, 0.005]

# Bộ tham số đã được tối ưu trong notebook (dùng để mở app tức thì; có nút chạy lại trực tiếp)
NOTEBOOK_BBADX_PORT = {"bb_window": 20, "bb_std": 1.0, "adx_threshold": 45, "w_bb": 1.0}
NOTEBOOK_RSIMACD_PORT = {"rsi_period": 14, "macd": (12, 26, 9), "w_rsi": 0.5}
# Đơn mã: tham số notebook chọn bằng Hyperopt 100 lượt + Validation (Bước 9–11 và 13)
NOTEBOOK_BB_SINGLE = {
    "ACB": {"bb_window": 24, "bb_std": 1.25},
    "FPT": {"bb_window": 20, "bb_std": 1.75},
    "VNM": {"bb_window": 10, "bb_std": 1.5},
    "HPG": {"bb_window": 14, "bb_std": 2.0},
    "SSI": {"bb_window": 16, "bb_std": 1.5},
}
NOTEBOOK_BBADX_SINGLE = {"ACB": {"bb_window": 18, "bb_std": 1.25}}
NOTEBOOK_WFO_CFGS = [
    (
        ("2022-01-01", "2022-07-01", "2022-12-31"),
        {"bb_window": 20, "bb_std": 1.0, "adx_threshold": 45, "w_bb": 1.0},
        {"rsi_period": 14, "macd": (12, 26, 9), "w_rsi": 0.5},
    ),
    (
        ("2022-07-01", "2023-01-01", "2023-06-30"),
        {"bb_window": 20, "bb_std": 1.0, "adx_threshold": 55, "w_bb": 1.0},
        {"rsi_period": 14, "macd": (8, 21, 5), "w_rsi": 0.5},
    ),
    (
        ("2023-01-01", "2023-07-01", "2023-12-31"),
        {"bb_window": 20, "bb_std": 2.0, "adx_threshold": 55, "w_bb": 1.0},
        {"rsi_period": 10, "macd": (12, 26, 9), "w_rsi": 0.5},
    ),
]
DEFAULT_PORT_GRID = {
    "bb_window": [20, 26],
    "bb_std": [1.0, 2.0],
    "adx_threshold": [25, 35, 45, 55],
    "w_bb": [0.5, 1.0],
}
DEFAULT_RM_GRID = {
    "rsi_period": [10, 14],
    "macd": [(12, 26, 9), (8, 21, 5)],
    "w_rsi": [0.3, 0.5, 0.7],
}
SINGLE_SPACE_CFG = {
    "bb_window": (10, 60, 2),
    "bb_std": (1.0, 3.0, 0.25),
}

LABEL_BB = "BB+ADX – Min Variance"
LABEL_EW = "BB+ADX – Chia đều"
LABEL_RM = "RSI+MACD (đối chứng) – Min Variance"
LABEL_VNI = "VNINDEX (mua và giữ)"

PALETTE = {
    LABEL_BB: "#0284c7",
    LABEL_EW: "#10b981",
    LABEL_RM: "#f59e0b",
    LABEL_VNI: "#64748b",
}

METRIC_ROWS = [
    "Total Return [%]",
    "CAGR [%]",
    "Volatility (Ann.) [%]",
    "Sharpe Ratio",
    "Sortino Ratio",
    "Max. Drawdown [%]",
]


# ============================================================
# 3. HÀM ĐỌC & CHUẨN HÓA DỮ LIỆU (BƯỚC 3–4 CỦA NOTEBOOK)
# ============================================================
def detect_date_format(date_series: pd.Series, candidates=DATE_FORMAT_CANDIDATES) -> str:
    """Tìm định dạng ngày duy nhất parse được 100% giá trị."""
    s = pd.Series(date_series).dropna().astype(str).str.strip()
    s = s[s != ""]
    if s.empty:
        raise ValueError("Cột ngày rỗng, không thể xác định định dạng.")
    fully_parsed = []
    for fmt in candidates:
        rate = pd.to_datetime(s, format=fmt, errors="coerce").notna().mean()
        if rate == 1.0:
            fully_parsed.append(fmt)
    if len(fully_parsed) == 1:
        return fully_parsed[0]
    if not fully_parsed:
        # Fallback linh hoạt nếu file upload có định dạng khác
        sample_rate = pd.to_datetime(s, errors="coerce").notna().mean()
        if sample_rate == 1.0:
            return "MIXED"
        raise ValueError("Không định dạng ngày nào parse được 100% giá trị trong cột date.")
    raise ValueError(f"Định dạng ngày mơ hồ: {fully_parsed}. Vui lòng dùng định dạng rõ ràng (ví dụ YYYY-MM-DD hoặc MM/DD/YYYY).")


@st.cache_data(show_spinner="Đang tải dữ liệu thị trường HOSE (2020–2023)...")
def load_raw_dataset(uploaded_bytes: bytes | None, uploaded_name: str | None) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Đọc dữ liệu từ file upload, file cục bộ hoặc tự động tải từ GitHub công khai."""
    if uploaded_bytes is not None and uploaded_name:
        compression = "gzip" if uploaded_name.lower().endswith(".gz") else None
        df_raw = pd.read_csv(
            io.BytesIO(uploaded_bytes),
            encoding="utf-8-sig",
            low_memory=False,
            dtype={"date": str, "ticker": str},
            compression=compression,
        )
        source_label = f"File tải lên: {uploaded_name}"
    else:
        found_local = next((p for p in LOCAL_CANDIDATES if os.path.exists(p)), None)
        if found_local is not None:
            df_raw = pd.read_csv(
                found_local,
                encoding="utf-8-sig",
                low_memory=False,
                dtype={"date": str, "ticker": str},
            )
            source_label = f"Dữ liệu cục bộ: {found_local}"
        else:
            raw_bytes = None
            used_mirror = ""
            last_errs: list[str] = []
            for mirror_name, url in DATA_MIRROR_URLS:
                for attempt in range(2):
                    try:
                        req = urllib.request.Request(
                            url,
                            headers={
                                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                                "Connection": "close",
                            },
                        )
                        with urllib.request.urlopen(req, timeout=30) as resp:
                            data = resp.read()
                        if len(data) > 10_000:
                            raw_bytes = data
                            used_mirror = mirror_name
                            break
                    except Exception as err:
                        last_errs.append(f"{mirror_name} (lần {attempt + 1}): {err}")
                        time.sleep(0.8 * (attempt + 1))
                if raw_bytes is not None:
                    break
            if raw_bytes is None:
                detail = "; ".join(last_errs[-3:])
                raise RuntimeError(
                    "Không thể tự tải dữ liệu HOSE_2020_2023.csv.gz sau khi thử nhiều máy chủ dự phòng "
                    f"({detail}). Vui lòng tải lại trang hoặc upload file .csv/.csv.gz ở bảng điều khiển bên trái."
                )
            # Lưu cache tạm để các lần mở sau chạy tức thì ngay cả khi mạng chập chờn
            try:
                with open(TEMP_CACHE_FILE, "wb") as cf:
                    cf.write(raw_bytes)
            except OSError:
                pass
            df_raw = pd.read_csv(
                io.BytesIO(raw_bytes),
                encoding="utf-8-sig",
                low_memory=False,
                dtype={"date": str, "ticker": str},
                compression="gzip",
            )
            source_label = f"{used_mirror}: BTN5-BollingerBands-HOSE (HOSE_2020_2023.csv.gz)"

    df = df_raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"File dữ liệu thiếu các cột bắt buộc: {missing}")
    extra_cols = [c for c in df.columns if c not in EXPECTED_COLS]
    df = df[EXPECTED_COLS].copy()

    # Chuẩn hóa mã và ngày
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    date_fmt = detect_date_format(df["date"])
    if date_fmt == "MIXED":
        dates = pd.to_datetime(df["date"].astype(str).str.strip(), errors="coerce").dt.normalize()
    else:
        dates = pd.to_datetime(df["date"].astype(str).str.strip(), format=date_fmt, errors="coerce").dt.normalize()
    df["date"] = dates

    num_cols = ["open", "high", "low", "close", "volume", "adj_open", "adj_high", "adj_low", "adj_close"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    n_dup_rows = int(df.duplicated().sum())
    n_dup_keys = int(df.duplicated(subset=["ticker", "date"]).sum())
    n_missing_cells = int(df.isna().sum().sum())
    all_tickers = sorted(df["ticker"].dropna().unique().tolist())
    index_found = [t for t in all_tickers if t in INDEX_TICKERS]
    stock_tickers = [t for t in all_tickers if t not in INDEX_TICKERS]

    audit = {
        "Nguồn dữ liệu": source_label,
        "Số dòng gốc": len(df_raw),
        "Số cột gốc": int(df_raw.shape[1]),
        "Số cột thừa đã loại": len(extra_cols),
        "Số mã cổ phiếu": len(stock_tickers),
        "Chỉ số tách riêng": ", ".join(index_found) if index_found else "Không có",
        "Định dạng ngày": date_fmt,
        "Ngày đầu tiên": str(df["date"].min().date()),
        "Ngày cuối cùng": str(df["date"].max().date()),
        "Số ngày giao dịch": int(df["date"].nunique()),
        "Số ô thiếu": n_missing_cells,
        "Số dòng trùng": n_dup_rows,
        "Trùng khóa (ticker, date)": n_dup_keys,
        "stock_tickers": stock_tickers,
        "index_tickers": index_found,
        "extra_cols": extra_cols,
    }
    return df, source_label, audit


def prepare_stock_data(
    df_full: pd.DataFrame,
    ticker: str,
    use_adjusted_price: bool = True,
    invalid_ohlc: str = "drop",
) -> pd.DataFrame:
    """Chuẩn hóa OHLCV của một mã cổ phiếu (đồng bộ 100% Bước 4 của notebook)."""
    tk = ticker.strip().upper()
    if use_adjusted_price:
        price_map = {"adj_open": "Open", "adj_high": "High", "adj_low": "Low", "adj_close": "Close"}
    else:
        price_map = {"open": "Open", "high": "High", "low": "Low", "close": "Close"}

    sub = df_full.loc[df_full["ticker"] == tk].copy()
    if sub.empty:
        raise ValueError(f"Không tìm thấy mã {tk} trong dữ liệu.")

    sub = sub.rename(columns=price_map)
    sub = sub[["date", "Open", "High", "Low", "Close", "volume"]].rename(columns={"volume": "Volume"})
    sub = sub.dropna(subset=["date", "Open", "High", "Low", "Close"])
    sub["Volume"] = sub["Volume"].fillna(0.0)
    sub = sub.sort_values("date", kind="mergesort").drop_duplicates(subset="date", keep="last")

    tol = 1e-6 * sub["Close"].abs() + 1e-9
    max_oc = sub[["Open", "Close"]].max(axis=1)
    min_oc = sub[["Open", "Close"]].min(axis=1)
    bad = (
        (sub[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (sub["High"] < max_oc - tol)
        | (sub["Low"] > min_oc + tol)
        | (sub["High"] < sub["Low"] - tol)
        | (sub["Volume"] < 0)
    )
    if bad.any() and invalid_ohlc == "drop":
        sub = sub.loc[~bad].copy()
    if invalid_ohlc != "keep":
        new_high = sub[["Open", "High", "Low", "Close"]].max(axis=1)
        new_low = sub[["Open", "High", "Low", "Close"]].min(axis=1)
        sub["High"], sub["Low"] = new_high, new_low

    sub = sub.set_index("date")
    sub.index.name = "Date"
    return sub.astype(float)


# ============================================================
# 4. CHỈ BÁO KỸ THUẬT & ĐÁNH GIÁ HIỆU QUẢ
# ============================================================
def compute_bollinger_bands(close: pd.Series, bb_window: int = 20, bb_std: float = 2.0) -> pd.DataFrame:
    w, k = int(round(bb_window)), float(bb_std)
    close = close.astype(float)
    middle = close.rolling(window=w, min_periods=w).mean()
    sigma = close.rolling(window=w, min_periods=w).std(ddof=0)
    return pd.DataFrame(
        {
            "BB_Middle": middle,
            "BB_Upper": middle + k * sigma,
            "BB_Lower": middle - k * sigma,
            "BB_Std": sigma,
        },
        index=close.index,
    )


def compute_adx(df: pd.DataFrame, n: int = ADX_WINDOW) -> pd.DataFrame:
    """Tính +DI, -DI và ADX theo Wilder (alpha = 1/n)."""
    high, low, close = (df[c].astype(float) for c in ("High", "Low", "Close"))
    up, down = high.diff(), -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    wilder = lambda s: s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    atr = wilder(tr).replace(0, np.nan)
    plus_di = 100.0 * wilder(plus_dm) / atr
    minus_di = 100.0 * wilder(minus_dm) / atr
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return pd.DataFrame({"+DI": plus_di, "-DI": minus_di, "ADX": wilder(dx)}, index=df.index)


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame | None = None,
    initial_capital: float | None = None,
    trading_days: int = TRADING_DAYS,
    rf_annual: float = RF_ANNUAL,
) -> dict[str, Any]:
    """Tính chỉ tiêu hiệu quả từ equity curve (đồng bộ Bước 8 của notebook)."""
    eq = pd.Series(equity, dtype=float).dropna()
    if len(eq) < 2:
        return {k: np.nan for k in METRIC_ROWS + ["Equity Start", "Equity Final", "Sessions", "# Trades", "Win Rate [%]", "Profit Factor", "Avg. Trade [%]"]}
    base = float(initial_capital) if initial_capital is not None else float(eq.iloc[0])
    rets = eq.pct_change()
    rets.iloc[0] = eq.iloc[0] / base - 1.0
    n = len(rets)
    growth = float(eq.iloc[-1]) / base
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    rf_daily = (1.0 + rf_annual) ** (1.0 / trading_days) - 1.0
    excess = rets - rf_daily
    std = float(rets.std(ddof=1))
    ex_arr = excess.to_numpy(dtype=float)
    downside = float(np.sqrt(np.mean(np.minimum(ex_arr, 0.0) ** 2)))
    drawdown = eq / np.maximum(eq.cummax(), base) - 1.0

    out: dict[str, Any] = {
        "Start": eq.index[0],
        "End": eq.index[-1],
        "Sessions": n,
        "Equity Start": base,
        "Equity Final": float(eq.iloc[-1]),
        "Total Return [%]": (growth - 1.0) * 100.0,
        "CAGR [%]": (growth ** (1.0 / years) - 1.0) * 100.0 if years > 0 and growth > 0 else np.nan,
        "Annualized Return [%]": (growth ** (trading_days / n) - 1.0) * 100.0 if growth > 0 else np.nan,
        "Volatility (Ann.) [%]": std * np.sqrt(trading_days) * 100.0,
        "Sharpe Ratio": float(excess.mean()) / std * np.sqrt(trading_days) if std > 0 else np.nan,
        "Sortino Ratio": float(excess.mean()) / downside * np.sqrt(trading_days) if downside > 0 else np.nan,
        "Max. Drawdown [%]": float(drawdown.min()) * 100.0,
        "# Trades": np.nan,
        "Win Rate [%]": np.nan,
        "Profit Factor": np.nan,
        "Avg. Trade [%]": np.nan,
    }
    if trades is not None:
        out["# Trades"] = int(len(trades))
        if len(trades):
            pnl = trades["PnL"].astype(float)
            gross_profit = float(pnl[pnl > 0].sum())
            gross_loss = float(-pnl[pnl < 0].sum())
            out["Win Rate [%]"] = float((pnl > 0).mean() * 100.0)
            out["Profit Factor"] = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else np.nan)
            out["Avg. Trade [%]"] = float(trades["ReturnPct"].mean() * 100.0)
    return out


def buy_and_hold_equity(close: pd.Series, cash: float, commission: float) -> pd.Series:
    eq = cash * (1.0 - commission) * close.astype(float) / float(close.iloc[0])
    eq = eq.copy()
    eq.iloc[-1] = eq.iloc[-1] * (1.0 - commission)
    return eq.rename("Buy & Hold")


def edge_params(chosen: dict[str, Any], space: dict[str, Any]) -> list[str]:
    edges = {
        k: v[:2] if isinstance(v, tuple) else (v[0], v[-1])
        for k, v in space.items()
        if isinstance(v, tuple) or len(v) >= 3
    }
    return [k for k, e in edges.items() if chosen.get(k) in e]


# ============================================================
# 5. ĐỘNG CƠ DANH MỤC TOP 5 (BƯỚC 13 — VECTOR HÓA TĂNG TỐC)
# ============================================================
def build_market_from_panel(
    panel: dict[str, pd.DataFrame],
    adx_window: int = ADX_WINDOW,
    lookback: int = 60,
) -> dict[str, Any]:
    """Tạo bảng thị trường dùng chung (Open, Close, Volume, Mark, Ret, ADX, DI, Liq)."""
    px_open = pd.DataFrame({tk: d["Open"] for tk, d in panel.items()}).sort_index()
    px_close = pd.DataFrame({tk: d["Close"] for tk, d in panel.items()}).sort_index()
    px_vol = pd.DataFrame({tk: d["Volume"] for tk, d in panel.items()}).sort_index()
    adx_map = {tk: compute_adx(d, n=adx_window) for tk, d in panel.items()}
    adx_df = pd.DataFrame({tk: a["ADX"] for tk, a in adx_map.items()}).reindex(px_close.index)
    di_df = pd.DataFrame({tk: a["+DI"] - a["-DI"] for tk, a in adx_map.items()}).reindex(px_close.index)
    ret_df = px_close.pct_change(fill_method=None)
    liq_df = (px_close * px_vol).rolling(lookback, min_periods=lookback).median()
    valid_hist = ret_df.notna().rolling(lookback, min_periods=lookback).sum() == lookback

    dates = px_close.index
    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule = {dates[dates.get_loc(t) + 1]: t for t in month_end if dates.get_loc(t) + 1 < len(dates)}

    return {
        "Open": px_open,
        "Close": px_close,
        "Volume": px_vol,
        "Mark": px_close.ffill(),
        "Ret": ret_df,
        "ADX": adx_df,
        "DI": di_df,
        "Liq": liq_df,
        "ValidHist": valid_hist,
        "Dates": dates,
        "MonthEnd": month_end,
        "Schedule": schedule,
        "Lookback": lookback,
        "_bb_cache": {},
        "_rm_cache": {},
    }


@st.cache_resource(show_spinner="Đang xây dựng ma trận chỉ báo cho toàn bộ cổ phiếu HOSE...")
def get_market_data(
    source_key: str,
    df_full: pd.DataFrame,
    stock_tickers: tuple[str, ...],
    use_adjusted_price: bool,
    lookback: int,
    adx_window: int = ADX_WINDOW,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], pd.Series]:
    panel = {
        tk: prepare_stock_data(df_full, tk, use_adjusted_price=use_adjusted_price)
        for tk in stock_tickers
    }
    mkt = build_market_from_panel(panel, adx_window=adx_window, lookback=lookback)
    if "VNINDEX" in df_full["ticker"].values:
        vni = prepare_stock_data(df_full, "VNINDEX", use_adjusted_price=use_adjusted_price)["Close"]
    else:
        # Dự phòng chỉ số đều nếu file upload không có VNINDEX
        vni = mkt["Close"].pct_change(fill_method=None).mean(axis=1).fillna(0.0)
        vni = (100.0 * (1.0 + vni).cumprod()).rename("VNINDEX")
    return panel, mkt, vni


def _get_pct_b_df(mkt: dict[str, Any], bb_window: int, bb_std: float) -> pd.DataFrame:
    key = (int(bb_window), round(float(bb_std), 6))
    cache = mkt.setdefault("_bb_cache", {})
    if key not in cache:
        c = mkt["Close"]
        mid = c.rolling(key[0], min_periods=key[0]).mean()
        sd = c.rolling(key[0], min_periods=key[0]).std(ddof=0)
        denom = (2.0 * key[1] * sd).replace(0.0, np.nan)
        cache[key] = (c - (mid - key[1] * sd)) / denom
    return cache[key]


def _get_rsi_macd(mkt: dict[str, Any], rsi_period: int, macd: tuple[int, int, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = (int(rsi_period), tuple(int(x) for x in macd))
    cache = mkt.setdefault("_rm_cache", {})
    if key not in cache:
        c = mkt["Close"]
        fast, slow, sig = key[1]
        d = c.diff()
        up = d.clip(lower=0).ewm(alpha=1.0 / key[0], adjust=False, min_periods=key[0]).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1.0 / key[0], adjust=False, min_periods=key[0]).mean()
        rsi = (100.0 - 100.0 / (1.0 + up / dn)).mask((up == 0) & (dn == 0), 50.0)
        line = c.ewm(span=fast, adjust=False, min_periods=fast).mean() - c.ewm(span=slow, adjust=False, min_periods=slow).mean()
        macd_n = (line - line.ewm(span=sig, adjust=False, min_periods=sig).mean()) / c
        cache[key] = (rsi, macd_n)
    return cache[key]


def select_top_with_details(
    mkt: dict[str, Any],
    day: pd.Timestamp,
    cfg: dict[str, Any],
    held: pd.Index | tuple[str, ...] = (),
    top_n: int = 5,
    liq_drop_pct: float = 20.0,
) -> tuple[pd.Index, pd.DataFrame]:
    """Chấm điểm toàn thị trường tại ngày `day` (chỉ dùng dữ liệu <= `day`)."""
    lookback = int(mkt["Lookback"])
    pos = mkt["Dates"].get_loc(day)
    if pos + 1 < lookback:
        return pd.Index([]), pd.DataFrame()

    base = mkt["ValidHist"].iloc[pos]
    liq = mkt["Liq"].iloc[pos]
    liq_cut = liq.quantile(liq_drop_pct / 100.0)
    ok = base & (liq >= liq_cut)

    if "rsi_period" in cfg:
        rsi_df, macd_df = _get_rsi_macd(mkt, cfg["rsi_period"], cfg["macd"])
        rsi, macd_n = rsi_df.iloc[pos], macd_df.iloc[pos]
        stay = (rsi <= 80.0) & (macd_n > 0.0)
        ok = ok & rsi.between(50.0, 80.0) & (macd_n > 0.0)
        a, b, w = rsi, macd_n, float(cfg["w_rsi"])
        detail_df = pd.DataFrame(
            {"RSI": rsi, "MACD_hist/giá": macd_n, "Thanh khoản (TV)": liq, "Đạt lọc mua": ok}
        )
    else:
        pct_b = _get_pct_b_df(mkt, cfg["bb_window"], cfg["bb_std"]).iloc[pos]
        adx = mkt["ADX"].iloc[pos]
        di = mkt["DI"].iloc[pos]
        strong_down = (adx >= float(cfg["adx_threshold"])) & (di < 0.0)
        stay = (pct_b < 1.0) & ~strong_down
        ok = ok & (pct_b > 0.0) & (pct_b < 0.5) & pct_b.notna() & ~strong_down
        a, b, w = 1.0 - pct_b, di, float(cfg["w_bb"])
        detail_df = pd.DataFrame(
            {"%B": pct_b, "ADX(14)": adx, "+DI − −DI": di, "Thanh khoản (TV)": liq, "Xu hướng giảm mạnh": strong_down, "Đạt lọc mua": ok}
        )

    score = (w * a[ok].rank(pct=True) + (1.0 - w) * b[ok].rank(pct=True)).sort_values(ascending=False, kind="mergesort")
    keep = [tk for tk in held if bool((stay & base).get(tk, False))]
    picked = keep + [tk for tk in score.index if tk not in keep][: max(0, top_n - len(keep))]
    detail_df["Điểm xếp hạng"] = score
    detail_df["Trạng thái"] = "Loại"
    detail_df.loc[ok, "Trạng thái"] = "Ứng viên đạt lọc"
    for tk in picked:
        if tk in detail_df.index:
            detail_df.loc[tk, "Trạng thái"] = "Giữ tiếp" if tk in keep else "Mua mới (Top)"
    return pd.Index(picked), detail_df


def cap_weights(w: np.ndarray, total: float, cap: float) -> np.ndarray:
    """Đưa tỷ trọng về 0 ≤ w ≤ cap và tổng = total; phần lệch chỉ chia cho mã còn dư địa."""
    w = np.clip(np.asarray(w, dtype=float), 0.0, cap)
    for _ in range(20):
        diff = min(total, len(w) * cap) - float(w.sum())
        free = w < cap - 1e-12 if diff > 0 else w > 1e-12
        if abs(diff) <= 1e-12 or not free.any():
            break
        w[free] = np.clip(w[free] + diff / free.sum(), 0.0, cap)
    return w


def portfolio_weights(
    mkt: dict[str, Any],
    day: pd.Timestamp,
    names: pd.Index,
    equal: bool = False,
    max_w: float = 0.30,
) -> pd.Series:
    """Minimum Variance (Ledoit-Wolf + SLSQP) có trần tỷ trọng; phần còn lại giữ tiền mặt."""
    n = len(names)
    if n == 0:
        return pd.Series(dtype=float)
    invested = min(1.0, n * max_w)
    w0 = np.full(n, invested / n)
    if equal or n <= 1 or np.isclose(invested, n * max_w):
        return pd.Series(w0, index=names, dtype=float)

    lookback = int(mkt["Lookback"])
    ret_arr = mkt["Ret"].loc[:day, names].tail(lookback).to_numpy(dtype=float)
    if ret_arr.shape[0] < 2 or np.isnan(ret_arr).any():
        return pd.Series(w0, index=names, dtype=float)
    cov = LedoitWolf().fit(ret_arr).covariance_
    tr = float(np.trace(cov)) / n
    if not np.isfinite(tr) or tr <= 0:
        return pd.Series(w0, index=names, dtype=float)
    cov = cov / tr
    sol = minimize(
        lambda w: float(w @ cov @ w),
        w0,
        jac=lambda w: 2.0 * cov @ w,
        method="SLSQP",
        bounds=[(0.0, max_w)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - invested}],
    )
    if not sol.success:
        return pd.Series(w0, index=names, dtype=float)
    return pd.Series(cap_weights(sol.x, invested, max_w), index=names, dtype=float)


def portfolio_backtest(
    mkt: dict[str, Any],
    cfg: dict[str, Any],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cash_init: float,
    commission: float,
    equal: bool = False,
    top_n: int = 5,
    max_w: float = 0.30,
    liq_drop_pct: float = 20.0,
) -> tuple[pd.Series, pd.DataFrame]:
    """Mô phỏng danh mục tái cân bằng hằng tháng (đồng bộ 100% Bước 13.2)."""
    dates = mkt["Dates"]
    schedule = mkt["Schedule"]
    mask = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    sub_dates = dates[mask]
    if len(sub_dates) < 2:
        raise ValueError("Kỳ mô phỏng cần ít nhất 2 phiên giao dịch.")

    cash = float(cash_init)
    hold = pd.Series(dtype=float)
    equity = pd.Series(index=sub_dates, dtype=float)
    logs: list[dict[str, Any]] = []

    open_df, vol_df, mark_df = mkt["Open"], mkt["Volume"], mkt["Mark"]
    # Danh mục chỉ đổi vào ngày tái cân bằng, nên định giá cả đoạn giữa hai lần bằng một phép nhân ma trận
    starts = sorted({0, *(i for i, d in enumerate(sub_dates) if d in schedule)})
    for i0, i1 in zip(starts, starts[1:] + [len(sub_dates)]):
        day, seg = sub_dates[i0], sub_dates[i0:i1]
        op = open_df.loc[day]
        vol = vol_df.loc[day]
        blocked = len(hold) > 0 and ((vol[hold.index] <= 0).any() or op[hold.index].isna().any())
        if day in schedule and not blocked:
            sig = schedule[day]
            picked, _ = select_top_with_details(
                mkt, sig, cfg, held=hold.index, top_n=top_n, liq_drop_pct=liq_drop_pct
            )
            w = portfolio_weights(mkt, sig, picked, equal=equal, max_w=max_w)
            if len(w):
                untradable = (vol.reindex(w.index) <= 0) | op.reindex(w.index).isna()
                w.loc[untradable] = 0.0
            names = hold.index.union(w.index)
            old = (hold.reindex(names, fill_value=0.0) * op[names]).fillna(0.0)
            w = w.reindex(names, fill_value=0.0)
            before = cash + float(old.sum())
            if commission > 0 and before > 0:
                net = float(brentq(lambda x: x + commission * float((x * w - old).abs().sum()) - before, 0.0, before))
            else:
                net = before
            cash = net * (1.0 - float(w.sum()))
            target = net * w
            active = target[target > 1e-9]
            hold = active / op[active.index] if len(active) else pd.Series(dtype=float)
            row: dict[str, Any] = {"Ngày tín hiệu": sig, "Ngày khớp": day}
            for tk, wv in w[w > 0].items():
                row[tk] = float(wv)
            row["Tiền mặt"] = float(1.0 - w.sum())
            row["Vòng quay"] = float((target - old).abs().sum() / before) if before > 0 else 0.0
            logs.append(row)

        held_val = np.nansum(mark_df.loc[seg, hold.index].to_numpy(dtype=float) * hold.to_numpy(dtype=float), axis=1) if len(hold) else 0.0
        equity.loc[seg] = cash + held_val

    return equity.rename("Equity"), pd.DataFrame(logs)


def run_portfolio_grid_search(
    mkt: dict[str, Any],
    grid: dict[str, list[Any]],
    train_period: tuple[str, str],
    valid_period: tuple[str, str],
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    progress_cb=None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    cfgs = [dict(zip(grid.keys(), v)) for v in itertools.product(*grid.values())]
    rows = []
    total = len(cfgs)
    for i, c in enumerate(cfgs):
        eq_tr, _ = portfolio_backtest(mkt, c, *train_period, cash_init, commission, False, top_n, max_w, liq_drop_pct)
        eq_va, _ = portfolio_backtest(mkt, c, *valid_period, cash_init, commission, False, top_n, max_w, liq_drop_pct)
        m_tr = compute_metrics(eq_tr, initial_capital=cash_init)
        m_va = compute_metrics(eq_va, initial_capital=cash_init)
        rows.append(
            {
                **c,
                "Sharpe Training": m_tr["Sharpe Ratio"],
                "Sharpe Validation": m_va["Sharpe Ratio"],
                "Return Training [%]": m_tr["Total Return [%]"],
                "Return Validation [%]": m_va["Total Return [%]"],
                "MaxDD Validation [%]": m_va["Max. Drawdown [%]"],
            }
        )
        if progress_cb is not None:
            progress_cb((i + 1) / total, i + 1, total)

    df = pd.DataFrame(rows)
    df["Điểm chọn"] = df[["Sharpe Training", "Sharpe Validation"]].min(axis=1, skipna=False)
    best_idx = int(df["Điểm chọn"].fillna(-np.inf).to_numpy().argmax())
    best_cfg = cfgs[best_idx]
    return best_cfg, df.sort_values("Điểm chọn", ascending=False, na_position="last").reset_index(drop=True)


def chain_equity_curves(parts: dict[str, pd.Series], cash_init: float) -> pd.Series:
    out, base = [], float(cash_init)
    for eq in parts.values():
        seg = eq / float(cash_init) * base
        out.append(seg)
        base = float(seg.iloc[-1])
    return pd.concat(out)


# ============================================================
# 6. ĐỘNG CƠ ĐƠN MÃ (BƯỚC 5–10 — KHỚP CHÍNH XÁC BACKTESTING.PY)
# ============================================================
def find_position(df: pd.DataFrame, paras: dict[str, Any], strat: str = "BB") -> pd.Series:
    w, k = int(round(paras["bb_window"])), float(paras["bb_std"])
    close = df["Close"].astype(float)
    bands = compute_bollinger_bands(close, w, k)
    lower, upper = bands["BB_Lower"], bands["BB_Upper"]
    buy_sig = (close.shift(1) <= lower.shift(1)) & (close > lower)
    sell_sig = (close.shift(1) < upper.shift(1)) & (close >= upper)
    if strat == "BBADX":
        adx = compute_adx(df)
        strong_down = (adx["ADX"] >= float(paras["adx_threshold"])) & (adx["-DI"] > adx["+DI"])
        buy_sig = buy_sig & ~strong_down
        sell_sig = sell_sig | strong_down
    conflict = buy_sig & sell_sig
    pos = pd.Series(0.0, index=df.index, name="position")
    pos.loc[buy_sig & ~conflict] = 1.0
    pos.loc[sell_sig & ~conflict] = -1.0
    return pos


def backtest_single_stock(
    eval_df: pd.DataFrame,
    cash_init: float,
    commission: float,
    size: float = POSITION_SIZE,
) -> tuple[pd.Series, pd.DataFrame, float]:
    """
    Mô phỏng Long Only khớp giá mở cửa t+1, phí mỗi chiều, finalize_trades=True.
    Trả về (equity_series, trades_df, exposure_time_pct).
    """
    n = len(eval_df)
    idx = eval_df.index
    opens = eval_df["Open"].to_numpy(dtype=float)
    closes = eval_df["Close"].to_numpy(dtype=float)
    signals = eval_df["position"].fillna(0.0).to_numpy(dtype=float).copy()
    # Bỏ tín hiệu mua ở 2 phiên cuối (không đủ phiên khớp & nắm giữ)
    if n >= 2:
        signals[-2:] = np.where(signals[-2:] == 1.0, 0.0, signals[-2:])

    cash = float(cash_init)
    shares = 0
    entry_price = 0.0
    entry_bar = -1
    pending_order = 0  # 1 = buy next open, -1 = close next open
    equity = np.empty(n, dtype=float)
    in_pos_bars = 0
    trades: list[dict[str, Any]] = []

    for i in range(n):
        # 1. Khớp lệnh chờ từ phiên trước tại Open[i]
        if pending_order == 1 and shares == 0:
            ep = opens[i]
            qty = int(np.floor((cash * size) / (ep * (1.0 + commission))))
            if qty > 0:
                cash -= qty * ep * (1.0 + commission)
                shares = qty
                entry_price = ep
                entry_bar = i
            pending_order = 0
        elif pending_order == -1 and shares > 0:
            xp = opens[i]
            proceeds = shares * xp * (1.0 - commission)
            cost = shares * entry_price * (1.0 + commission)
            pnl = proceeds - cost
            ret_pct = (xp * (1.0 - commission)) / (entry_price * (1.0 + commission)) - 1.0
            trades.append(
                {
                    "Size": shares,
                    "EntryTime": idx[entry_bar],
                    "EntryPrice": entry_price,
                    "ExitTime": idx[i],
                    "ExitPrice": xp,
                    "PnL": pnl,
                    "ReturnPct": ret_pct,
                    "Duration (ngày)": (idx[i] - idx[entry_bar]).days,
                    "ClosedAtEnd": False,
                }
            )
            cash += proceeds
            shares = 0
            pending_order = 0
            in_pos_bars += 1  # Backtesting.py tính cả phiên bán vào Exposure

        # 2. Đánh dấu cuối phiên tại Close[i]
        if shares > 0:
            in_pos_bars += 1
        equity[i] = cash + shares * closes[i]

        # 3. Sinh lệnh chờ từ tín hiệu phiên i (khớp ở i+1; bỏ i=0 để khớp Backtesting.py start=1)
        if 1 <= i < n - 1:
            if signals[i] == 1.0 and shares == 0:
                pending_order = 1
            elif signals[i] == -1.0 and shares > 0:
                pending_order = -1

    # 4. Đóng vị thế mở cuối kỳ tại Open[-1] (như finalize_trades của Backtesting.py)
    if shares > 0:
        xp = opens[-1]
        proceeds = shares * xp * (1.0 - commission)
        cost = shares * entry_price * (1.0 + commission)
        pnl = proceeds - cost
        ret_pct = (xp * (1.0 - commission)) / (entry_price * (1.0 + commission)) - 1.0
        trades.append(
            {
                "Size": shares,
                "EntryTime": idx[entry_bar],
                "EntryPrice": entry_price,
                "ExitTime": idx[-1],
                "ExitPrice": xp,
                "PnL": pnl,
                "ReturnPct": ret_pct,
                "Duration (ngày)": (idx[-1] - idx[entry_bar]).days,
                "ClosedAtEnd": True,
            }
        )
        cash += proceeds
        shares = 0
        equity[-1] = cash

    eq_series = pd.Series(equity, index=idx, name="Equity")
    trades_df = pd.DataFrame(trades)
    exposure_pct = float(in_pos_bars / n * 100.0) if n > 0 else 0.0
    return eq_series, trades_df, exposure_pct


def run_single_on_period(
    df_stock: pd.DataFrame,
    paras: dict[str, Any],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cash_init: float,
    commission: float,
    strat: str = "BB",
) -> dict[str, Any]:
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    hist = df_stock.loc[:end_ts]
    pos = find_position(hist, paras, strat=strat)
    eval_df = hist.assign(position=pos).loc[start_ts:]
    eq, trades, exposure = backtest_single_stock(eval_df, cash_init, commission)
    m = compute_metrics(eq, trades, initial_capital=cash_init)
    m["Exposure Time [%]"] = exposure
    bh_eq = buy_and_hold_equity(eval_df["Close"], cash_init, commission)
    m_bh = compute_metrics(bh_eq, None, initial_capital=cash_init)
    m_bh["# Trades"] = 1
    m_bh["Exposure Time [%]"] = 100.0
    return {
        "equity": eq,
        "bh_equity": bh_eq,
        "trades": trades,
        "data": eval_df,
        "metrics": m,
        "bh_metrics": m_bh,
        "params": dict(paras),
    }


@st.cache_data(show_spinner="Đang quét toàn bộ 234 tổ hợp tham số Bollinger Bands...")
def single_full_grid_and_select(
    ticker: str,
    df_stock: pd.DataFrame,
    train_period: tuple[str, str],
    valid_period: tuple[str, str],
    cash_init: float,
    commission: float,
    min_trades_train: int = 6,
    min_trades_valid: int = 2,
    top_k: int = 10,
) -> dict[str, Any]:
    """Quét vét cạn 234/234 tổ hợp trên Training + chọn bộ ổn định trên Validation."""
    w_lo, w_hi, w_step = SINGLE_SPACE_CFG["bb_window"]
    s_lo, s_hi, s_step = SINGLE_SPACE_CFG["bb_std"]
    w_grid = list(range(w_lo, w_hi + 1, w_step))
    s_grid = list(np.round(np.arange(s_lo, s_hi + s_step / 2, s_step), 6))

    rows = []
    for w in w_grid:
        for k in s_grid:
            p = {"bb_window": w, "bb_std": k}
            res = run_single_on_period(df_stock, p, *train_period, cash_init, commission, strat="BB")
            m = res["metrics"]
            sh = m["Sharpe Ratio"]
            valid = bool(m["# Trades"] >= min_trades_train and pd.notna(sh) and np.isfinite(sh))
            rows.append(
                {
                    "bb_window": w,
                    "bb_std": k,
                    "sharpe": sh,
                    "total_return_pct": m["Total Return [%]"],
                    "max_dd_pct": m["Max. Drawdown [%]"],
                    "n_trades": m["# Trades"],
                    "win_rate_pct": m["Win Rate [%]"],
                    "valid": valid,
                }
            )
    grid_df = pd.DataFrame(rows)
    valid_df = grid_df[grid_df["valid"]].sort_values(["sharpe", "bb_window", "bb_std"], ascending=[False, True, True])
    if valid_df.empty:
        return {
            "grid_df": grid_df,
            "best_train": {"bb_window": 20, "bb_std": 2.0},
            "final_params": {"bb_window": 20, "bb_std": 2.0},
            "valid_cands": pd.DataFrame(),
            "note": f"Không có tổ hợp nào đạt tối thiểu {min_trades_train} giao dịch trên Training → dùng mặc định BB(20, 2).",
            "rank_corr": np.nan,
            "w_grid": w_grid,
            "s_grid": s_grid,
        }

    best_train = {"bb_window": int(valid_df.iloc[0]["bb_window"]), "bb_std": float(valid_df.iloc[0]["bb_std"])}
    cands = valid_df.head(top_k)

    # Đánh giá trên Validation + vùng lân cận ±1 bước để tránh đỉnh nhọn (spike)
    v_cache: dict[tuple[int, float], tuple[dict[str, Any], float, bool]] = {}

    def eval_valid(w: int, k: float):
        key = (int(w), round(float(k), 6))
        if key not in v_cache:
            r = run_single_on_period(df_stock, {"bb_window": key[0], "bb_std": key[1]}, *valid_period, cash_init, commission, strat="BB")
            m = r["metrics"]
            sv = m["Sharpe Ratio"]
            ok = bool(m["# Trades"] >= min_trades_valid and pd.notna(sv) and np.isfinite(sv))
            v_cache[key] = (m, float(sv) if pd.notna(sv) else np.nan, ok)
        return v_cache[key]

    cand_rows = []
    for rank, (_, r) in enumerate(cands.iterrows(), start=1):
        w0, k0 = int(r["bb_window"]), round(float(r["bb_std"]), 6)
        mv, sv, ok_self = eval_valid(w0, k0)
        nbr_vals = []
        for dw in (-w_step, 0, w_step):
            for dk in (-s_step, 0, s_step):
                if dw == 0 and dk == 0:
                    continue
                nw, nk = w0 + dw, round(k0 + dk, 6)
                if w_lo <= nw <= w_hi and s_lo - 1e-9 <= nk <= s_hi + 1e-9:
                    _, nsv, nok = eval_valid(nw, nk)
                    if nok:
                        nbr_vals.append(nsv)
        nbr_mean = float(np.mean(nbr_vals)) if nbr_vals else np.nan
        robust = (0.5 * sv + 0.5 * nbr_mean) if (ok_self and nbr_vals) else (sv if ok_self else np.nan)
        is_spike = bool(ok_self and nbr_vals and (sv - nbr_mean) > 0.3)
        cand_rows.append(
            {
                "Hạng Train": rank,
                "bb_window": w0,
                "bb_std": k0,
                "Train Sharpe": r["sharpe"],
                "Train Return [%]": r["total_return_pct"],
                "Train # Trades": int(r["n_trades"]),
                "Valid Sharpe": sv,
                "Valid Lân cận TB": nbr_mean,
                "Điểm ổn định (Robust)": robust,
                "Cảnh báo spike": is_spike,
                "Valid Return [%]": mv["Total Return [%]"],
                "Valid MaxDD [%]": mv["Max. Drawdown [%]"],
                "Valid # Trades": int(mv["# Trades"]),
                "Hợp lệ Valid": ok_self,
            }
        )
    cand_df = pd.DataFrame(cand_rows)
    ok_df = cand_df[cand_df["Hợp lệ Valid"]]
    if ok_df.empty:
        chosen = cand_df.iloc[0]
        note = "Không có tổ hợp hợp lệ trên Validation → giữ bộ tốt nhất Training."
    else:
        chosen = ok_df.sort_values(["Điểm ổn định (Robust)", "Valid Sharpe", "Hạng Train"], ascending=[False, False, True]).iloc[0]
        note = "Chọn tổ hợp có Điểm ổn định (0.5×Valid + 0.5×TB lân cận) cao nhất trong top-10 Training."
    final_params = {"bb_window": int(chosen["bb_window"]), "bb_std": float(chosen["bb_std"])}
    rank_corr = float(cand_df["Train Sharpe"].rank().corr(cand_df["Valid Sharpe"].rank())) if len(cand_df) > 2 else np.nan

    return {
        "grid_df": grid_df,
        "best_train": best_train,
        "final_params": final_params,
        "valid_cands": cand_df,
        "note": note,
        "rank_corr": rank_corr,
        "w_grid": w_grid,
        "s_grid": s_grid,
    }


@st.cache_data(show_spinner="Đang chạy Walk-Forward đơn mã...")
def single_walk_forward(
    df_stock: pd.DataFrame,
    cash_init: float,
    commission: float,
    train_bars: int = 250,
    test_bars: int = 126,
    min_trades: int = 3,
    min_test_bars: int = 30,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    n, idx = len(df_stock), df_stock.index
    warmup_bars = SINGLE_SPACE_CFG["bb_window"][1]
    w_lo, w_hi, w_step = SINGLE_SPACE_CFG["bb_window"]
    s_lo, s_hi, s_step = SINGLE_SPACE_CFG["bb_std"]
    w_grid = list(range(w_lo, w_hi + 1, w_step))
    s_grid = list(np.round(np.arange(s_lo, s_hi + s_step / 2, s_step), 6))

    folds, oos_rets = [], []
    start, k = warmup_bars, 0
    while start + train_bars + min_test_bars <= n:
        tr_s, tr_e = idx[start], idx[start + train_bars - 1]
        te_s_i = start + train_bars
        te_e_i = min(start + train_bars + test_bars, n) - 1
        te_s, te_e = idx[te_s_i], idx[te_e_i]

        best_p, best_sh, best_tr_ret = None, -np.inf, np.nan
        for w in w_grid:
            for sd in s_grid:
                r = run_single_on_period(df_stock, {"bb_window": w, "bb_std": sd}, tr_s, tr_e, cash_init, commission, strat="BB")
                m = r["metrics"]
                sh = m["Sharpe Ratio"]
                if m["# Trades"] >= min_trades and pd.notna(sh) and np.isfinite(sh) and sh > best_sh:
                    best_sh = float(sh)
                    best_p = {"bb_window": w, "bb_std": sd}
                    best_tr_ret = float(m["Total Return [%]"])

        bh_close = df_stock["Close"].loc[te_s:te_e]
        bh_ret = compute_metrics(buy_and_hold_equity(bh_close, cash_init, commission), initial_capital=cash_init)["Total Return [%]"]
        if best_p is None:
            ret_s = pd.Series(0.0, index=bh_close.index)
            folds.append({
                "Fold": k + 1, "Train": f"{tr_s.date()}→{tr_e.date()}", "Test": f"{te_s.date()}→{te_e.date()}",
                "bb_window": np.nan, "bb_std": np.nan, "IS Sharpe": np.nan, "IS Return [%]": np.nan,
                "OOS Return [%]": 0.0, "OOS Sharpe": np.nan, "OOS MaxDD [%]": 0.0, "OOS # Trades": 0,
                "B&H Return [%]": bh_ret,
            })
        else:
            run_oos = run_single_on_period(df_stock, best_p, te_s, te_e, cash_init, commission, strat="BB")
            eq = run_oos["equity"]
            ret_s = eq.pct_change()
            ret_s.iloc[0] = eq.iloc[0] / cash_init - 1.0
            m = run_oos["metrics"]
            folds.append({
                "Fold": k + 1, "Train": f"{tr_s.date()}→{tr_e.date()}", "Test": f"{te_s.date()}→{te_e.date()}",
                "bb_window": best_p["bb_window"], "bb_std": best_p["bb_std"],
                "IS Sharpe": best_sh, "IS Return [%]": best_tr_ret,
                "OOS Return [%]": m["Total Return [%]"], "OOS Sharpe": m["Sharpe Ratio"],
                "OOS MaxDD [%]": m["Max. Drawdown [%]"], "OOS # Trades": int(m["# Trades"]),
                "B&H Return [%]": bh_ret,
            })
        oos_rets.append(ret_s)
        start += test_bars
        k += 1

    all_r = pd.concat(oos_rets)
    oos_eq = (cash_init * (1.0 + all_r).cumprod()).rename("WFO ngoài mẫu")
    bh_eq = buy_and_hold_equity(df_stock["Close"].loc[all_r.index[0]:all_r.index[-1]], cash_init, commission)
    return pd.DataFrame(folds), oos_eq, bh_eq


# ============================================================
# 7. HÀM HỖ TRỢ BIỂU ĐỒ PLOTLY & XUẤT EXCEL
# ============================================================
def drawdown_series(eq: pd.Series, base_cash: float) -> pd.Series:
    return (eq / np.maximum(eq.cummax(), base_cash) - 1.0) * 100.0


def plot_equity_and_dd(
    curves: dict[str, pd.Series],
    cash_init: float,
    title: str,
    colors: dict[str, str] | None = None,
) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.11,
        row_heights=[0.66, 0.34],
        subplot_titles=("Giá trị tài sản chuẩn hóa (gốc = 100)", "Mức sụt giảm từ đỉnh – Drawdown (%)"),
    )
    for name, eq in curves.items():
        c = (colors or {}).get(name)
        dash = "dash" if "VNINDEX" in name or "Buy & Hold" in name else "solid"
        norm = eq / float(cash_init) * 100.0
        dd = drawdown_series(eq, cash_init)
        fig.add_trace(
            go.Scatter(
                x=norm.index, y=norm.values, name=name, mode="lines",
                line=dict(width=2.3, color=c, dash=dash),
                hovertemplate="%{x|%Y-%m-%d}<br>" + name + ": <b>%{y:.2f}</b><extra></extra>",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dd.index, y=dd.values, name=name, mode="lines", showlegend=False,
                line=dict(width=1.6, color=c, dash=dash),
                fill="tozeroy" if name == LABEL_BB or "BB tối ưu" in name else None,
                hovertemplate="%{x|%Y-%m-%d}<br>DD " + name + ": <b>%{y:.2f}%</b><extra></extra>",
            ),
            row=2, col=1,
        )
    fig.add_hline(y=100, line_dash="dot", line_color="gray", opacity=0.6, row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color="gray", opacity=0.6, row=2, col=1)
    fig.update_layout(
        title=dict(text=title, y=0.97, x=0.0, xanchor="left"),
        height=590,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="top", y=-0.10, xanchor="center", x=0.5),
        margin=dict(l=45, r=25, t=75, b=90),
        template="plotly_white",
    )
    fig.update_yaxes(title_text="Gốc = 100", row=1, col=1)
    fig.update_yaxes(title_text="DD (%)", row=2, col=1)
    return fig


def build_excel_bytes(sheets: dict[str, tuple[pd.DataFrame, bool]]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, (df, use_idx) in sheets.items():
            if df is None or df.empty:
                continue
            out = df.copy()
            if isinstance(out.columns, pd.MultiIndex):
                out.columns = [" | ".join(map(str, c)) for c in out.columns]
            for c in out.columns:
                if isinstance(out[c].dtype, pd.DatetimeTZDtype):
                    out[c] = out[c].dt.tz_localize(None)
                elif out[c].dtype == object:
                    out[c] = out[c].map(lambda v: str(v) if isinstance(v, (dict, list, tuple, set)) else v)
            out.to_excel(writer, sheet_name=name[:31], index=use_idx)
    buf.seek(0)
    return buf.getvalue()


def show_fig(fig: go.Figure, width: str = "stretch") -> None:
    """Một kiểu chung cho mọi biểu đồ: chữ to, lưới mờ, bớt nút thừa; màu nền theo theme sáng/tối."""
    fig.update_layout(font=dict(family="Inter, system-ui, sans-serif", size=13), title_font_size=16, hoverlabel=dict(font_size=13))
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
    st.plotly_chart(fig, width=width, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]})


def color_sign(v: Any) -> str:
    """Xanh khi dương, đỏ khi âm (dùng cho bảng)."""
    return "" if not isinstance(v, (int, float)) or pd.isna(v) or v == 0 else ("color: #059669" if v > 0 else "color: #dc2626")


def fmt_pct(val: Any, signed: bool = True) -> str:
    if val is None or pd.isna(val) or not np.isfinite(float(val)):
        return "—"
    return f"{float(val):+.2f}%" if signed else f"{float(val):.2f}%"


def fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or pd.isna(val) or not np.isfinite(float(val)):
        return "—"
    return f"{float(val):.{digits}f}"


@st.cache_data(show_spinner="Đang đối chứng đa mã...")
def run_multi_ticker_benchmark(
    source_key: str,
    tickers: tuple[str, ...],
    use_adjusted_price: bool,
    train_period: tuple[str, str],
    valid_period: tuple[str, str],
    test_period: tuple[str, str],
    cash_init: float,
    commission: float,
    use_notebook_params: bool,
    _panel: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        dft = _panel[tk]
        if use_notebook_params and tk in NOTEBOOK_BB_SINGLE:
            fp = NOTEBOOK_BB_SINGLE[tk]
        else:
            fp = single_full_grid_and_select(tk, dft, train_period, valid_period, cash_init, commission, min_trades_train=6)["final_params"]
        r_opt = run_single_on_period(dft, fp, *test_period, cash_init, commission, strat="BB")
        r_def = run_single_on_period(dft, {"bb_window": 20, "bb_std": 2.0}, *test_period, cash_init, commission, strat="BB")
        rows.append({
            "Mã": tk,
            "Tham số chọn": f"{fp['bb_window']}/{fp['bb_std']:g}",
            "BB tối ưu Return [%]": r_opt["metrics"]["Total Return [%]"],
            "BB (20/2) Return [%]": r_def["metrics"]["Total Return [%]"],
            "B&H Return [%]": r_opt["bh_metrics"]["Total Return [%]"],
            "BB tối ưu MaxDD [%]": r_opt["metrics"]["Max. Drawdown [%]"],
            "BB (20/2) MaxDD [%]": r_def["metrics"]["Max. Drawdown [%]"],
            "B&H MaxDD [%]": r_opt["bh_metrics"]["Max. Drawdown [%]"],
            "BB tối ưu Sharpe": r_opt["metrics"]["Sharpe Ratio"],
            "# Trades": int(r_opt["metrics"]["# Trades"]),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def strategy_story(
    source_key: str,
    use_adjusted_price: bool,
    lookback: int,
    cfg_items: tuple[tuple[str, Any], ...],
    periods_items: tuple[tuple[str, tuple[str, str]], ...],
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    _mkt: dict[str, Any],
    _logs: dict[tuple[str, str], pd.DataFrame],
) -> list[dict[str, Any]]:
    """Dựng lại từng lần tái cân bằng BB+ADX: số mã còn lại sau mỗi bộ lọc và các mã ADX can thiệp."""
    cfg = dict(cfg_items)
    story = []
    for pname, _ in periods_items:
        held = pd.Index([])
        for _, row in _logs[(pname, LABEL_BB)].iterrows():
            day = pd.Timestamp(row["Ngày tín hiệu"])
            picked, det = select_top_with_details(_mkt, day, cfg, held=held, top_n=top_n, liq_drop_pct=liq_drop_pct)
            weights = pd.to_numeric(row.drop(["Ngày tín hiệu", "Ngày khớp", "Tiền mặt", "Vòng quay"])).dropna()
            weights = weights[weights > 1e-6]
            if not det.empty:
                liq = det["Thanh khoản (TV)"]
                liquid = _mkt["ValidHist"].loc[day] & (liq >= liq.quantile(liq_drop_pct / 100.0))
                low_half = liquid & (det["%B"] > 0.0) & (det["%B"] < 0.5)
                down = det["Xu hướng giảm mạnh"].astype(bool)
                is_held = det.index.isin(held)
                story.append({
                    "period": pname,
                    "day": day,
                    "fill_day": pd.Timestamp(row["Ngày khớp"]),
                    "counts": [len(det), int(liquid.sum()), int(low_half.sum()), int((low_half & ~down).sum())],
                    "blocked": list(det.index[low_half & down & ~is_held]),
                    "forced": list(det.index[is_held & down & (det["%B"] < 1.0)]),
                    "taken": list(det.index[is_held & (det["%B"] >= 1.0)]),
                    "detail": det[det["Trạng thái"] != "Loại"].sort_values(["Trạng thái", "Điểm xếp hạng"], ascending=[False, False]),
                    "kept": [tk for tk in picked if tk in held],
                    "new": [tk for tk in picked if tk not in held],
                    "table": det.loc[picked, ["%B", "ADX(14)"]].assign(weight=weights.reindex(picked).fillna(0.0) * 100.0),
                    "cash": float(row["Tiền mặt"]) * 100.0,
                })
            held = pd.Index(weights.index)
    return story


@st.cache_data(show_spinner="Đang so sánh các ngưỡng ADX...")
def compare_adx_thresholds(
    source_key: str,
    use_adjusted_price: bool,
    lookback: int,
    cfg_items: tuple[tuple[str, Any], ...],
    thresholds: tuple[float, ...],
    periods_items: tuple[tuple[str, tuple[str, str]], ...],
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    _mkt: dict[str, Any],
) -> pd.DataFrame:
    """Giữ nguyên mọi tham số, chỉ đổi ngưỡng ADX (inf = tắt bộ lọc)."""
    rows = []
    for thr in thresholds:
        cfg = {**dict(cfg_items), "adx_threshold": thr}
        row: dict[str, Any] = {"Ngưỡng ADX": "Tắt ADX" if np.isinf(thr) else f"{thr:g}"}
        logs = {}
        for pname, (s, e) in periods_items:
            eq, logs[(pname, LABEL_BB)] = portfolio_backtest(
                _mkt, cfg, s, e, cash_init, commission, False, top_n, max_w, liq_drop_pct
            )
            m = compute_metrics(eq, initial_capital=cash_init)
            row[f"Lãi {pname} [%]"] = m["Total Return [%]"]
            row[f"MaxDD {pname} [%]"] = m["Max. Drawdown [%]"]
        story = strategy_story(
            source_key, use_adjusted_price, lookback, tuple(cfg.items()), periods_items,
            cash_init, commission, top_n, max_w, liq_drop_pct, _mkt, logs,
        )
        row["Lượt loại mua"] = sum(len(it["blocked"]) for it in story)
        row["Lượt buộc bán"] = sum(len(it["forced"]) for it in story)
        rows.append(row)
    return pd.DataFrame(rows)


def capm_stats(equity: pd.Series | None, vnindex: pd.Series, period: tuple[Any, Any], cash_init: float, rf_annual: float) -> dict[str, float]:
    """Hồi quy CAPM theo ngày: (Rp − Rf) = α + β(Rm − Rf) + ε. equity=None nghĩa là chính VNINDEX.

    Phiên đầu kỳ được so cùng ngày: danh mục tính từ vốn ban đầu, VNINDEX tính từ giá đóng cửa phiên liền trước.
    """
    vni = vnindex.dropna()
    days = vni.loc[pd.Timestamp(period[0]):pd.Timestamp(period[1])].index
    if equity is not None:
        days = days.intersection(equity.index)
    prev = vni.loc[:days[0]].iloc[:-1]
    mkt_ret = vni.reindex(days).pct_change()
    mkt_ret.iloc[0] = vni[days[0]] / prev.iloc[-1] - 1.0 if len(prev) else 0.0
    if equity is None:
        ret = mkt_ret
    else:
        ret = equity.reindex(days).pct_change()
        ret.iloc[0] = equity[days[0]] / cash_init - 1.0
    rf = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS) - 1.0
    ex_p, ex_m = ret - rf, mkt_ret - rf
    fit = linregress(ex_m, ex_p)
    out = {
        "Beta": fit.slope,
        "Sharpe": ex_p.mean() / ex_p.std() * np.sqrt(TRADING_DAYS),
        "Treynor": ex_p.mean() * TRADING_DAYS / fit.slope,
        "Alpha Jensen [%/năm]": fit.intercept * TRADING_DAYS * 100.0,
        "t-stat": np.nan, "p-value": np.nan, "Information Ratio": np.nan,
        "R²": fit.rvalue ** 2,
        "Lãi TB [%/năm]": ret.mean() * TRADING_DAYS * 100.0,
        "Biến động [%/năm]": ret.std() * np.sqrt(TRADING_DAYS) * 100.0,
    }
    if equity is not None:
        active = ret - mkt_ret
        out["t-stat"] = fit.intercept / fit.intercept_stderr
        out["p-value"] = 2.0 * float(student_t.sf(abs(out["t-stat"]), len(ret) - 2))
        out["Information Ratio"] = active.mean() / active.std() * np.sqrt(TRADING_DAYS)
    return out


def plot_risk_return(rows: pd.DataFrame, rf_annual: float, title: str) -> go.Figure:
    """Mặt phẳng rủi ro – lợi suất của 4 danh mục và đường CML đi qua VNINDEX."""
    fig = go.Figure()
    mk = rows.loc[LABEL_VNI]
    x_max = float(rows["Biến động [%/năm]"].max()) * 1.15
    slope = (mk["Lãi TB [%/năm]"] - rf_annual * 100.0) / mk["Biến động [%/năm]"]
    fig.add_trace(go.Scatter(
        x=[0, x_max], y=[rf_annual * 100.0, rf_annual * 100.0 + slope * x_max], mode="lines",
        name="Đường CML (Rf nối VNINDEX)", line=dict(color="#94a3b8", dash="dash", width=2), hoverinfo="skip",
    ))
    for lbl, r in rows.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["Biến động [%/năm]"]], y=[r["Lãi TB [%/năm]"]], mode="markers", name=lbl,
            marker=dict(size=15, color=PALETTE[lbl], line=dict(width=2, color="white")),
            hovertemplate=lbl + "<br>Biến động %{x:.1f}%<br>Lãi TB %{y:.1f}%/năm<extra></extra>",
        ))
    fig.update_layout(
        title=title, height=440, template="plotly_white", xaxis_title="Rủi ro σ (%/năm)", yaxis_title="Lãi trung bình (%/năm)",
        legend=dict(orientation="h", yanchor="top", y=-0.28, x=0), margin=dict(l=45, r=20, t=50, b=125),
    )
    return fig


def plot_efficient_frontier(mkt: dict[str, Any], day: pd.Timestamp, names: pd.Index, max_w: float) -> go.Figure | None:
    """Đường biên hiệu quả của rổ vừa chọn, cùng cửa sổ và cùng trần tỷ trọng với Minimum Variance."""
    n = len(names)
    if n * max_w <= 1.0 + 1e-9:
        return None  # chỉ có 1 cách chia vốn nên không có đường biên
    rets = mkt["Ret"].loc[:day, names].tail(int(mkt["Lookback"]))
    if rets.isna().any().any():
        return None
    mu = rets.mean().to_numpy() * TRADING_DAYS * 100.0
    cov = LedoitWolf().fit(rets.to_numpy()).covariance_ * TRADING_DAYS * 1e4
    scale = float(np.trace(cov)) / n
    risk = lambda w: float(np.sqrt(w @ cov @ w))
    w_mv = portfolio_weights(mkt, day, names, max_w=max_w).to_numpy()
    w_ew = np.full(n, 1.0 / n)

    def extreme(order: np.ndarray) -> float:
        w, left = np.zeros(n), 1.0
        for i in order:
            w[i] = min(max_w, left)
            left -= w[i]
        return float(w @ mu)

    pts, w0 = [], w_ew
    for target in np.linspace(extreme(np.argsort(mu)), extreme(np.argsort(-mu)), 25):
        sol = minimize(
            lambda w: float(w @ cov @ w) / scale, w0, jac=lambda w: 2.0 * cov @ w / scale, method="SLSQP",
            bounds=[(0.0, max_w)] * n,
            constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}, {"type": "eq", "fun": lambda w, t=target: (w @ mu - t) / 100.0}],
        )
        if sol.success:
            pts.append((risk(sol.x), float(target)))
            w0 = sol.x
    mv_x, mv_y = risk(w_mv), float(w_mv @ mu)
    upper = [(mv_x, mv_y)] + [q for q in pts if q[1] > mv_y]
    lower = [q for q in pts if q[1] < mv_y] + [(mv_x, mv_y)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[q[0] for q in lower], y=[q[1] for q in lower], mode="lines", name="Phần không hiệu quả",
                             line=dict(color="#94a3b8", dash="dot", width=2), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[q[0] for q in upper], y=[q[1] for q in upper], mode="lines", name="Đường biên hiệu quả",
                             line=dict(color="#0284c7", width=3), hovertemplate="σ %{x:.1f}%<br>Lãi %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=np.sqrt(np.diag(cov)), y=mu, mode="markers+text", text=list(names), textposition="top center", cliponaxis=False,
                             name="Từng cổ phiếu", marker=dict(size=9, color="#64748b"),
                             hovertemplate="%{text}<br>σ %{x:.1f}%<br>Lãi %{y:.1f}%<extra></extra>"))
    for lbl, x, y, clr, sym in (("Minimum Variance", mv_x, mv_y, "#dc2626", "star"),
                                ("Chia đều", risk(w_ew), float(w_ew @ mu), "#10b981", "diamond")):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", name=lbl, marker=dict(size=16, color=clr, symbol=sym, line=dict(width=1.5, color="white")),
                                 hovertemplate=lbl + "<br>σ %{x:.1f}%<br>Lãi %{y:.1f}%<extra></extra>"))
    fig.update_layout(
        title=f"Đường biên hiệu quả của {n} mã – ngày {day:%d/%m/%Y}", height=430, template="plotly_white",
        xaxis_title="Rủi ro σ (%/năm)", yaxis_title="Lãi trung bình quá khứ (%/năm)",
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0), margin=dict(l=45, r=20, t=50, b=95),
    )
    return fig


def split_price_move(run: dict[str, Any]) -> dict[str, float]:
    """Tách mức tăng giá cả kỳ theo lúc đang giữ và lúc đứng ngoài (nhân dồn, chưa trừ phí)."""
    close, tr = run["data"]["Close"], run["trades"]
    if tr.empty:
        return {"Trước lệnh mua đầu": (close.iloc[-1] / close.iloc[0] - 1.0) * 100.0, "Khi đang giữ": 0.0, "Sau khi bán, chờ mua lại": 0.0, "Sau lệnh cuối": 0.0}
    ep, xp = tr["EntryPrice"].to_numpy(dtype=float), tr["ExitPrice"].to_numpy(dtype=float)
    return {
        "Trước lệnh mua đầu": (ep[0] / close.iloc[0] - 1.0) * 100.0,
        "Khi đang giữ": (np.prod(xp / ep) - 1.0) * 100.0,
        "Sau khi bán, chờ mua lại": (np.prod(ep[1:] / xp[:-1]) - 1.0) * 100.0,
        "Sau lệnh cuối": (close.iloc[-1] / xp[-1] - 1.0) * 100.0,
    }


def plot_stock_chart(
    title: str,
    data: pd.DataFrame,
    bands: pd.DataFrame,
    adx: pd.DataFrame,
    threshold: float,
    shade: bool,
    trades: pd.DataFrame | None = None,
    blocked_days: Any = (),
    sig_day: pd.Timestamp | None = None,
) -> go.Figure:
    """Nến + dải Bollinger + lệnh ở trên, ADX/±DI ở dưới; nền đỏ là vùng giảm mạnh."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.70, 0.30], vertical_spacing=0.10,
                        subplot_titles=(title, "Chỉ báo ADX(14), +DI, −DI"))
    fig.add_trace(go.Candlestick(
        x=data.index, open=data["Open"], high=data["High"], low=data["Low"], close=data["Close"],
        name="Giá", increasing_line_color="#16a34a", decreasing_line_color="#dc2626",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=bands.index, y=bands["BB_Middle"], name="Đường giữa (SMA)", line=dict(color="#0284c7", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bands.index, y=bands["BB_Upper"], name="Dải trên", line=dict(color="#ef4444", width=1.0, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=bands.index, y=bands["BB_Lower"], name="Dải dưới", line=dict(color="#22c55e", width=1.0, dash="dash"),
                             fill="tonexty", fillcolor="rgba(2, 132, 199, 0.06)"), row=1, col=1)
    if trades is not None and not trades.empty:
        for name, t_col, p_col, sym, clr in (("Khớp mua", "EntryTime", "EntryPrice", "triangle-up", "#15803d"),
                                             ("Khớp bán", "ExitTime", "ExitPrice", "triangle-down", "#b91c1c")):
            fig.add_trace(go.Scatter(x=trades[t_col], y=trades[p_col], mode="markers", name=name,
                                     marker=dict(symbol=sym, size=13, color=clr, line=dict(width=1, color="white"))), row=1, col=1)
    for col, name, clr, width in (("ADX", "ADX(14)", "#8b5cf6", 2.0), ("+DI", "+DI", "#16a34a", 1.1), ("-DI", "−DI", "#dc2626", 1.1)):
        fig.add_trace(go.Scatter(x=adx.index, y=adx[col], name=name, line=dict(color=clr, width=width)), row=2, col=1)
    fig.add_hline(y=threshold, line_dash="dot", line_color="#d97706", row=2, col=1)
    if shade:
        down = (adx["ADX"] >= threshold) & (adx["-DI"] > adx["+DI"])
        for _, seg in down[down].groupby((down != down.shift()).cumsum()[down]):
            end = data.index[min(data.index.get_loc(seg.index[-1]) + 1, len(data) - 1)]
            fig.add_vrect(x0=seg.index[0], x1=end, fillcolor="#dc2626", opacity=0.13, line_width=0, row="all", col=1)
        if down.any():
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Vùng giảm mạnh",
                                     marker=dict(symbol="square", size=13, color="rgba(220, 38, 38, 0.25)")), row=1, col=1)
    if len(blocked_days):
        fig.add_trace(go.Scatter(
            x=list(blocked_days), y=data.loc[list(blocked_days), "Low"] * 0.985, mode="markers", name="⛔ ADX chặn mua",
            marker=dict(symbol="x", size=12, color="#dc2626", line=dict(width=1, color="white")),
            hovertemplate="%{x|%d/%m/%Y}: BB báo mua nhưng ADX chặn<extra></extra>",
        ), row=1, col=1)
    fig.update_xaxes(tickformat="%d/%m/%y")
    if sig_day is not None:
        fig.add_vline(x=sig_day, line_color="#7c3aed", line_width=2, row="all", col=1)
    fig.update_layout(
        height=640, xaxis_rangeslider_visible=False, template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.09, xanchor="center", x=0.5), margin=dict(l=45, r=25, t=45, b=90),
    )
    return fig


def plot_early_exit(ticker: str, run: dict[str, Any], sessions: int = 20) -> tuple[go.Figure, dict[str, Any]] | None:
    """Vẽ lệnh bán ở dải trên mà sau đó giá còn chạy xa nhất trong `sessions` phiên."""
    data, best = run["data"], None
    for _, tr in run["trades"].iterrows():
        after = data["Close"].loc[tr["ExitTime"]:].iloc[: sessions + 1]
        up = (float(after.max()) / tr["ExitPrice"] - 1.0) * 100.0
        if not tr["ClosedAtEnd"] and (best is None or up > best["up"]):
            best = {"up": up, "peak_day": after.idxmax(), "peak": float(after.max()), **tr.to_dict()}
    if best is None:
        return None
    bands = run["bands"]
    i0, i1 = data.index.get_loc(best["EntryTime"]), data.index.get_loc(best["ExitTime"])
    win = data.index[max(0, i0 - 12): i1 + sessions + 12]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=win, y=bands.loc[win, "BB_Upper"], name="Dải trên", line=dict(color="#ef4444", width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=win, y=bands.loc[win, "BB_Lower"], name="Dải dưới", line=dict(color="#22c55e", width=1.2, dash="dash"),
                             fill="tonexty", fillcolor="rgba(2, 132, 199, 0.06)"))
    fig.add_trace(go.Scatter(x=win, y=data.loc[win, "Close"], name="Giá đóng cửa", line=dict(color="#6366f1", width=2)))
    for lbl, x, y, sym, clr, pos in (
        ("Mua", best["EntryTime"], best["EntryPrice"], "triangle-up", "#15803d", "bottom center"),
        ("Bán khi chạm dải trên", best["ExitTime"], best["ExitPrice"], "triangle-down", "#b91c1c", "top left"),
        (f"Giá chạy thêm {best['up']:.1f}%", best["peak_day"], best["peak"], "circle-open", "#d97706", "top center"),
    ):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[lbl], textposition=pos, showlegend=False,
                                 marker=dict(size=14, symbol=sym, color=clr, line=dict(width=2 if "open" in sym else 1, color=clr if "open" in sym else "white")),
                                 hovertemplate=lbl + "<br>%{x|%d/%m/%Y}: %{y:.2f}<extra></extra>"))
    fig.add_vrect(x0=best["ExitTime"], x1=best["peak_day"], fillcolor="#f59e0b", opacity=0.12, line_width=0)
    fig.update_layout(title=f"{ticker}: bán xong giá vẫn bám dải trên", height=370, template="plotly_white",
                      xaxis=dict(tickformat="%d/%m/%y"),
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin=dict(l=45, r=20, t=50, b=60))
    return fig, best


@st.cache_data(show_spinner=False)
def single_sensitivity(
    source_key: str, ticker: str, use_adjusted_price: bool, cfgs: tuple[tuple[int, float], ...],
    period: tuple[str, str], cash_init: float, commission: float, _df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for w, k in cfgs:
        m = run_single_on_period(_df, {"bb_window": w, "bb_std": k}, *period, cash_init, commission, strat="BB")["metrics"]
        rows.append({"bb_window": w, "bb_std": k, "Sharpe": m["Sharpe Ratio"], "Return [%]": m["Total Return [%]"]})
    return pd.DataFrame(rows)


def plot_filter_funnel(item: dict[str, Any], liq_drop_pct: float, adx_threshold: float) -> go.Figure:
    n_final = len(item["kept"]) + len(item["new"])
    left = item["counts"] + [n_final]
    dropped = [0] + [a - b for a, b in zip(item["counts"], item["counts"][1:])] + [0]
    labels = [
        "Toàn bộ mã HOSE",
        f"Bỏ {liq_drop_pct:g}% thanh khoản thấp",
        "Giá ở nửa dưới dải BB",
        f"⛔ ADX: bỏ mã giảm mạnh (≥{adx_threshold:g})",
        "Danh mục tháng này",
    ]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=left, orientation="h", marker_color=["#0284c7"] * 4 + ["#15803d"],
        text=[f"<b>{v}</b>" for v in left[:4]] + [f"<b>{n_final}</b> (giữ {len(item['kept'])}, mua mới {len(item['new'])})"],
        textposition=["inside"] * 4 + ["outside"], insidetextanchor="start", cliponaxis=False,
        hovertemplate="%{y}: còn <b>%{x}</b> mã<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=dropped, orientation="h", marker_color=["#cbd5e1"] * 3 + ["#dc2626", "#cbd5e1"],
        text=[f"−{v}" if v else "" for v in dropped], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: loại <b>%{x}</b> mã<extra></extra>",
    ))
    fig.update_layout(
        barmode="stack", bargap=0.28, showlegend=False, height=330, template="plotly_white",
        title=f"Từ {left[0]} mã còn {n_final} mã – cuối ngày {item['day']:%d/%m/%Y}",
        margin=dict(l=10, r=20, t=50, b=10),
        xaxis=dict(visible=False, range=[0, left[0] * 1.12]),
        yaxis=dict(autorange="reversed", automargin=True, tickfont=dict(size=13)),
    )
    return fig


def plot_adx_timeline(story: list[dict[str, Any]]) -> go.Figure:
    months = [f"{it['day']:%m/%Y}" for it in story]
    fig = go.Figure()
    for key, name, color in (("blocked", "Loại khỏi danh sách mua", "#dc2626"), ("forced", "Buộc bán mã đang giữ", "#7c3aed")):
        fig.add_trace(go.Bar(
            x=months, y=[len(it[key]) for it in story], name=name, marker_color=color,
            customdata=[", ".join(it[key]) or "không có" for it in story],
            hovertemplate="%{x}: <b>%{y}</b> mã<br>%{customdata}<extra>" + name + "</extra>",
        ))
    start = 0
    for pname in dict.fromkeys(it["period"] for it in story):
        n = sum(it["period"] == pname for it in story)
        if start:
            fig.add_vline(x=start - 0.5, line_dash="dot", line_color="#94a3b8")
        fig.add_annotation(x=start + (n - 1) / 2, y=1.08, yref="paper", text=pname, showarrow=False, font=dict(color="#475569"))
        start += n
    fig.update_layout(
        barmode="stack", bargap=0.2, height=340, template="plotly_white",
        title="ADX can thiệp vào tháng nào? (số mã mỗi tháng)",
        margin=dict(l=40, r=20, t=75, b=95), xaxis=dict(type="category", tickangle=-45, nticks=22),
        yaxis=dict(rangemode="tozero"), legend=dict(orientation="h", yanchor="top", y=-0.32, x=0),
    )
    return fig


@st.cache_data(show_spinner=False)
def cached_period_portfolios(
    source_key: str,
    use_adjusted_price: bool,
    lookback: int,
    cfg_bb_items: tuple[tuple[str, Any], ...],
    cfg_rm_items: tuple[tuple[str, Any], ...],
    periods_items: tuple[tuple[str, tuple[str, str]], ...],
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    rf_annual: float,
    _mkt: dict[str, Any],
    _vnindex: pd.Series,
) -> tuple[dict[tuple[str, str], pd.Series], dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    return compute_period_portfolios(
        mkt=_mkt,
        vnindex=_vnindex,
        cfg_bb=dict(cfg_bb_items),
        cfg_rm=dict(cfg_rm_items),
        periods=dict(periods_items),
        cash_init=cash_init,
        commission=commission,
        top_n=top_n,
        max_w=max_w,
        liq_drop_pct=liq_drop_pct,
        rf_annual=rf_annual,
    )


@st.cache_data(show_spinner=False)
def cached_fee_sensitivity(
    source_key: str,
    use_adjusted_price: bool,
    lookback: int,
    cfg_bb_items: tuple[tuple[str, Any], ...],
    cfg_rm_items: tuple[tuple[str, Any], ...],
    test_period: tuple[str, str],
    cash_init: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    _mkt: dict[str, Any],
    _vnindex: pd.Series,
) -> pd.DataFrame:
    cfg_bb = dict(cfg_bb_items)
    cfg_rm = dict(cfg_rm_items)
    fee_rows = []
    for f in FEE_LIST:
        eq_b, _ = portfolio_backtest(_mkt, cfg_bb, *test_period, cash_init, f, False, top_n, max_w, liq_drop_pct)
        eq_r, _ = portfolio_backtest(_mkt, cfg_rm, *test_period, cash_init, f, False, top_n, max_w, liq_drop_pct)
        eq_v = buy_and_hold_equity(_vnindex.loc[test_period[0]:test_period[1]], cash_init, f)
        for lbl, eq in ((LABEL_BB, eq_b), (LABEL_RM, eq_r), (LABEL_VNI, eq_v)):
            m = compute_metrics(eq, initial_capital=cash_init)
            fee_rows.append({"Phí (%)": f * 100, "Chiến lược": lbl, "Total Return [%]": m["Total Return [%]"], "Sharpe": m["Sharpe Ratio"]})
    return pd.DataFrame(fee_rows)


def freeze_folds(folds: list[tuple[tuple[str, str, str], dict[str, Any], dict[str, Any]]]) -> tuple:
    """Đổi cấu hình từng fold thành khóa cache dùng được."""
    frz = lambda c: tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in c.items()))
    return tuple((tuple(d), frz(bb), frz(rm)) for d, bb, rm in folds)


@st.cache_data(show_spinner=False)
def evaluate_wfo_schedule(
    source_key: str,
    use_adjusted_price: bool,
    lookback: int,
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    _mkt: dict[str, Any],
    rf_annual: float,
    fold_items: tuple[tuple[tuple[str, str, str], tuple, tuple], ...],
    _vnindex: pd.Series,
) -> dict[str, Any]:
    wfo_cfg_rows = []
    wfo_parts: dict[str, dict[str, pd.Series]] = {LABEL_BB: {}, LABEL_RM: {}, LABEL_VNI: {}}
    for (_, t_start, t_end), bb_items, rm_items in fold_items:
        bb_c, rm_c = dict(bb_items), dict(rm_items)
        t_ts, e_ts = pd.Timestamp(t_start), pd.Timestamp(t_end)
        fold_lbl = f"{t_ts:%m/%Y}–{e_ts:%m/%Y}"
        wfo_cfg_rows.append({"Giai đoạn": fold_lbl, "BB+ADX": str(bb_c), "RSI+MACD": str(rm_c)})
        wfo_parts[LABEL_BB][fold_lbl], _ = portfolio_backtest(_mkt, bb_c, t_ts, e_ts, cash_init, commission, False, top_n, max_w, liq_drop_pct)
        wfo_parts[LABEL_RM][fold_lbl], _ = portfolio_backtest(_mkt, rm_c, t_ts, e_ts, cash_init, commission, False, top_n, max_w, liq_drop_pct)
        wfo_parts[LABEL_VNI][fold_lbl] = buy_and_hold_equity(_vnindex.loc[t_ts:e_ts], cash_init, commission)

    wfo_chains = {k: chain_equity_curves(v, cash_init) for k, v in wfo_parts.items()}
    wfo_ret_df = pd.DataFrame({
        k: {fl: compute_metrics(eq, initial_capital=cash_init)["Total Return [%]"] for fl, eq in parts.items()}
        for k, parts in wfo_parts.items()
    })
    wfo_sum_df = pd.DataFrame({
        k: compute_metrics(eq, initial_capital=cash_init, rf_annual=rf_annual) for k, eq in wfo_chains.items()
    }).T[METRIC_ROWS].astype(float)
    return {
        "cfgs": pd.DataFrame(wfo_cfg_rows),
        "ret_df": wfo_ret_df,
        "sum_df": wfo_sum_df,
        "chains": wfo_chains,
    }


def compute_period_portfolios(
    mkt: dict[str, Any],
    vnindex: pd.Series,
    cfg_bb: dict[str, Any],
    cfg_rm: dict[str, Any],
    periods: dict[str, tuple[str, str]],
    cash_init: float,
    commission: float,
    top_n: int,
    max_w: float,
    liq_drop_pct: float,
    rf_annual: float = RF_ANNUAL,
) -> tuple[dict[tuple[str, str], pd.Series], dict[tuple[str, str], pd.DataFrame], pd.DataFrame]:
    curves: dict[tuple[str, str], pd.Series] = {}
    logs: dict[tuple[str, str], pd.DataFrame] = {}
    rows = []
    for pname, (s, e) in periods.items():
        for lbl, cfg, eq_flag in ((LABEL_BB, cfg_bb, False), (LABEL_EW, cfg_bb, True), (LABEL_RM, cfg_rm, False)):
            eq, lg = portfolio_backtest(mkt, cfg, s, e, cash_init, commission, eq_flag, top_n, max_w, liq_drop_pct)
            curves[(pname, lbl)] = eq
            logs[(pname, lbl)] = lg
            m = compute_metrics(eq, initial_capital=cash_init, rf_annual=rf_annual)
            turnover = float(lg["Vòng quay"].mean() * 100.0) if len(lg) else np.nan
            rows.append({
                "Kỳ": pname, "Chiến lược": lbl,
                "Equity Final": m["Equity Final"],
                "Total Return [%]": m["Total Return [%]"],
                "CAGR [%]": m["CAGR [%]"],
                "Volatility (Ann.) [%]": m["Volatility (Ann.) [%]"],
                "Sharpe Ratio": m["Sharpe Ratio"],
                "Sortino Ratio": m["Sortino Ratio"],
                "Max. Drawdown [%]": m["Max. Drawdown [%]"],
                "Vòng quay TB/tháng [%]": turnover,
            })
        vni_sub = vnindex.loc[pd.Timestamp(s):pd.Timestamp(e)]
        eq_vni = buy_and_hold_equity(vni_sub, cash_init, commission)
        curves[(pname, LABEL_VNI)] = eq_vni
        mv = compute_metrics(eq_vni, initial_capital=cash_init, rf_annual=rf_annual)
        rows.append({
            "Kỳ": pname, "Chiến lược": LABEL_VNI,
            "Equity Final": mv["Equity Final"],
            "Total Return [%]": mv["Total Return [%]"],
            "CAGR [%]": mv["CAGR [%]"],
            "Volatility (Ann.) [%]": mv["Volatility (Ann.) [%]"],
            "Sharpe Ratio": mv["Sharpe Ratio"],
            "Sortino Ratio": mv["Sortino Ratio"],
            "Max. Drawdown [%]": mv["Max. Drawdown [%]"],
            "Vòng quay TB/tháng [%]": np.nan,
        })
    summary_df = pd.DataFrame(rows)
    return curves, logs, summary_df


# ============================================================
# 8. SIDEBAR CẤU HÌNH TẬP TRUNG
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Bảng điều khiển")
    st.caption("Mọi thay đổi được tính toán trực tiếp trên dữ liệu thật.")

    uploaded = st.file_uploader(
        "Tải file dữ liệu khác (tùy chọn)",
        type=["csv", "gz"],
        help="Bỏ trống để tự động nạp HOSE_2020_2023.csv.gz từ GitHub công khai.",
    )
    use_adjusted_price = st.toggle("Dùng giá điều chỉnh (adj_*)", value=True)
    cash_init = st.number_input("Vốn ban đầu (CASH)", min_value=10_000, max_value=1_000_000_000, value=1_000_000, step=100_000)
    commission_pct = st.slider("Phí giao dịch mỗi chiều (%)", min_value=0.0, max_value=0.50, value=0.15, step=0.05)
    commission = commission_pct / 100.0
    rf_pct = st.slider(
        "Lãi suất phi rủi ro Rf (%/năm)", min_value=0.0, max_value=10.0, value=0.0, step=0.5,
        help="Notebook dùng Rf = 0. Rf dùng cho Sharpe, Treynor, Alpha của danh mục; việc chọn tham số vẫn theo Rf = 0 như notebook.",
    )
    rf_annual = rf_pct / 100.0

    st.markdown("### 💼 Ràng buộc danh mục Top N")
    port_top_n = st.slider("Số mã tối đa mỗi tháng (Top N)", min_value=2, max_value=10, value=5, step=1)
    port_max_w_pct = st.slider("Tỷ trọng tối đa / mã (%)", min_value=15, max_value=50, value=30, step=5)
    port_max_w = port_max_w_pct / 100.0
    port_lookback = st.select_slider("Cửa sổ ước lượng (phiên)", options=[40, 60, 90, 120], value=60)
    port_liq_drop = st.slider("Loại thanh khoản thấp nhất (%)", min_value=0, max_value=50, value=20, step=5)

    with st.expander("📅 Tùy chỉnh chia kỳ thời gian"):
        tr_s = st.date_input("Training bắt đầu", pd.Timestamp(DEFAULT_TRAIN[0]).date())
        tr_e = st.date_input("Training kết thúc", pd.Timestamp(DEFAULT_TRAIN[1]).date())
        va_s = st.date_input("Validation bắt đầu", pd.Timestamp(DEFAULT_VALID[0]).date())
        va_e = st.date_input("Validation kết thúc", pd.Timestamp(DEFAULT_VALID[1]).date())
        te_s = st.date_input("Testing bắt đầu", pd.Timestamp(DEFAULT_TEST[0]).date())
        te_e = st.date_input("Testing kết thúc", pd.Timestamp(DEFAULT_TEST[1]).date())

    if not (tr_s < tr_e < va_s < va_e < te_s < te_e):
        st.error("Các kỳ phải theo thứ tự Training < Validation < Testing và không chồng lấn.")
        st.stop()

    PERIODS = {
        "Training": (str(tr_s), str(tr_e)),
        "Validation": (str(va_s), str(va_e)),
        "Testing": (str(te_s), str(te_e)),
    }

    st.divider()
    if st.button("🔄 Khôi phục tham số chuẩn Notebook", width="stretch"):
        st.session_state["cfg_bb_port"] = dict(NOTEBOOK_BBADX_PORT)
        st.session_state["cfg_rm_port"] = dict(NOTEBOOK_RSIMACD_PORT)
        st.session_state.pop("port_grid_bb_df", None)
        st.session_state.pop("port_grid_rm_df", None)
        st.session_state.pop("wfo_port_result", None)
        st.rerun()

    st.markdown(
        '<div class="small-note">Nguồn dữ liệu mặc định:<br>'
        '<a href="https://github.com/t162003-lab/BTN5-BollingerBands-HOSE" target="_blank">'
        'BTN5-BollingerBands-HOSE</a><br>Khớp lệnh mở cửa t+1 · Long Only</div>',
        unsafe_allow_html=True,
    )

# Khởi tạo session state
if "cfg_bb_port" not in st.session_state:
    st.session_state["cfg_bb_port"] = dict(NOTEBOOK_BBADX_PORT)
if "cfg_rm_port" not in st.session_state:
    st.session_state["cfg_rm_port"] = dict(NOTEBOOK_RSIMACD_PORT)

# Tải dữ liệu & dựng bảng thị trường
try:
    uploaded_bytes = uploaded.getvalue() if uploaded is not None else None
    uploaded_name = uploaded.name if uploaded is not None else None
    df_full, source_label, audit_info = load_raw_dataset(uploaded_bytes, uploaded_name)
    stock_tickers: list[str] = audit_info["stock_tickers"]
    panel, mkt, vnindex = get_market_data(
        source_label,
        df_full,
        tuple(stock_tickers),
        use_adjusted_price=use_adjusted_price,
        lookback=port_lookback,
        adx_window=ADX_WINDOW,
    )
except Exception as e:
    st.error(f"Không thể nạp hoặc xử lý dữ liệu: {e}")
    st.stop()

# Cấu hình đúng như notebook → dùng tham số đơn mã của notebook; đổi cấu hình → app tự quét lưới 234 tổ hợp
is_notebook_cfg = (
    uploaded is None and use_adjusted_price and cash_init == 1_000_000 and abs(commission - 0.0015) < 1e-9
    and PERIODS == {"Training": DEFAULT_TRAIN, "Validation": DEFAULT_VALID, "Testing": DEFAULT_TEST}
)

cfg_bb_active = st.session_state["cfg_bb_port"]
cfg_rm_active = st.session_state["cfg_rm_port"]

# Chạy backtest danh mục cho bộ tham số đang chọn (đã cache theo tham số)
with st.spinner("Đang mô phỏng danh mục Top N trên dữ liệu HOSE..."):
    port_curves, port_logs, port_summary_df = cached_period_portfolios(
        source_key=source_label,
        use_adjusted_price=use_adjusted_price,
        lookback=port_lookback,
        cfg_bb_items=tuple(sorted(cfg_bb_active.items())),
        cfg_rm_items=tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in cfg_rm_active.items())),
        periods_items=tuple(PERIODS.items()),
        cash_init=cash_init,
        commission=commission,
        top_n=port_top_n,
        max_w=port_max_w,
        liq_drop_pct=port_liq_drop,
        rf_annual=rf_annual,
        _mkt=mkt,
        _vnindex=vnindex,
    )

# ============================================================
# 9. HERO BANNER
# ============================================================
st.markdown(
    f"""
    <div class="hero-banner">
        <h1>📈 Tối ưu hóa Danh mục Đầu tư – Bollinger Bands &amp; ADX (HOSE)</h1>
        <p>Ứng dụng trình bày kết quả nghiên cứu định lượng: so sánh <b>Bollinger Bands thuần</b>, bộ lọc xu hướng <b>BB + ADX</b>,
        và <b>Danh mục Top {port_top_n} cổ phiếu Minimum Variance</b> tái cân bằng hằng tháng với đối chứng <b>RSI + MACD</b> và <b>VNINDEX</b>.</p>
        <div class="hero-badges">
            <span class="hero-badge">🏦 {len(stock_tickers)} cổ phiếu HOSE + VNINDEX</span>
            <span class="hero-badge">📅 {audit_info['Ngày đầu tiên']} → {audit_info['Ngày cuối cùng']} ({audit_info['Số ngày giao dịch']} phiên)</span>
            <span class="hero-badge">🎯 BB({cfg_bb_active['bb_window']}; {cfg_bb_active['bb_std']:g}) · ADX ≥ {cfg_bb_active['adx_threshold']:g}</span>
            <span class="hero-badge">💰 Vốn {cash_init:,.0f} · Phí {commission_pct:.2f}%/chiều · Rf {rf_pct:g}%</span>
            <span class="hero-badge">⚖️ Min Variance (Ledoit–Wolf, trần {port_max_w_pct}%)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 10. HỆ THỐNG 5 TAB TRÌNH BÀY & TỐI ƯU HÓA
# ============================================================
tab_strategy, tab_alloc, tab_perf, tab_single, tab_check = st.tabs([
    "🧭 1. Chiến lược",
    "🔬 2. Phân bổ vốn",
    "📊 3. Hiệu quả",
    "📈 4. Từng cổ phiếu",
    "🛡️ 5. Kiểm định & Hạn chế",
])

# ------------------------------------------------------------
# TAB 1: CHIẾN LƯỢC (BƯỚC 1–4 CỦA QUY TRÌNH QUẢN TRỊ DANH MỤC)
# ------------------------------------------------------------
with tab_strategy:
    test_tbl = port_summary_df[port_summary_df["Kỳ"] == "Testing"].set_index("Chiến lược")
    r_bb = test_tbl.loc[LABEL_BB, "Total Return [%]"]
    r_ew = test_tbl.loc[LABEL_EW, "Total Return [%]"]
    r_rm = test_tbl.loc[LABEL_RM, "Total Return [%]"]
    r_vni = test_tbl.loc[LABEL_VNI, "Total Return [%]"]

    sh_bb = test_tbl.loc[LABEL_BB, "Sharpe Ratio"]
    dd_bb = test_tbl.loc[LABEL_BB, "Max. Drawdown [%]"]
    dd_vni = test_tbl.loc[LABEL_VNI, "Max. Drawdown [%]"]
    to_bb = test_tbl.loc[LABEL_BB, "Vòng quay TB/tháng [%]"]
    to_rm = test_tbl.loc[LABEL_RM, "Vòng quay TB/tháng [%]"]

    adx_thr_port = float(cfg_bb_active["adx_threshold"])
    st.markdown("### 🎯 Chiến lược trong 5 bước")
    st.markdown(
        f"""
        <div class="flow-grid">
            <div class="flow-step"><b>1. Mục tiêu</b>Lãi cao hơn VNINDEX, đồng thời giữ danh mục ít biến động nhất có thể.</div>
            <div class="flow-step"><b>2. Phân bổ tài sản</b>Cổ phiếu HOSE và tiền mặt. Mỗi mã tối đa {port_max_w_pct}% vốn, phần chưa mua được thì giữ tiền.</div>
            <div class="flow-step"><b>3. Chọn chiến lược</b>Chủ động (Active): mỗi tháng chọn lại mã. Đối chứng thụ động là mua và giữ VNINDEX.</div>
            <div class="flow-step"><b>4. Chọn cổ phiếu (TA)</b>Bollinger Bands tìm mã giá thấp, ADX bỏ mã đang giảm mạnh, còn tối đa {port_top_n} mã.</div>
            <div class="flow-step"><b>5. Đo hiệu quả</b>Sharpe, Treynor, Alpha Jensen và mức giảm sâu nhất, so với VNINDEX và RSI+MACD.</div>
        </div>
        <div class="arch">
            <div class="arch-box"><b>{len(stock_tickers)} mã HOSE</b>Cuối mỗi tháng: đủ {port_lookback} phiên dữ liệu, bỏ {port_liq_drop}% thanh khoản thấp nhất</div>
            <div class="arch-arrow">➜</div>
            <div class="arch-box"><b>Tín hiệu BB</b>BB({cfg_bb_active['bb_window']}; {cfg_bb_active['bb_std']:g}), giá ở nửa dưới dải</div>
            <div class="arch-arrow">➜</div>
            <div class="arch-box adx"><b>⛔ Cổng ADX</b>Bỏ mã giảm mạnh: ADX ≥ {adx_thr_port:g} và −DI &gt; +DI</div>
            <div class="arch-arrow">➜</div>
            <div class="arch-box"><b>Xếp hạng, giữ mã cũ</b>Giữ mã còn tốt, bù mã điểm cao, tối đa {port_top_n} mã</div>
            <div class="arch-arrow">➜</div>
            <div class="arch-box"><b>Chia vốn</b>Minimum Variance, tối đa {port_max_w_pct}% mỗi mã, dư thì giữ tiền</div>
        </div>
        <div class="arch-exec">⏱️ Tín hiệu chốt cuối ngày T, khớp ở <b>giá mở cửa ngày T+1</b>, phí {commission_pct:.2f}% mỗi chiều. Mã không có giao dịch thì không mua.</div>
        <div class="flow-grid">
            <div class="flow-step"><b>🟢 Mua khi</b>Giá ở nửa dưới dải BB({cfg_bb_active['bb_window']}; {cfg_bb_active['bb_std']:g}), tức 0 &lt; %B &lt; 0,5. Ưu tiên mã có điểm cao nhất.</div>
            <div class="flow-step"><b>🔵 Giữ khi</b>Giá chưa chạm dải trên và chưa rơi vào xu hướng giảm mạnh.</div>
            <div class="flow-step"><b>🔴 Bán khi</b>Giá chạm hoặc vượt dải trên (%B ≥ 1).</div>
            <div class="flow-step adx"><b>⛔ ADX can thiệp</b>ADX ≥ {adx_thr_port:g} và −DI &gt; +DI: không mua, đang giữ thì bán.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    story = strategy_story(
        source_key=source_label,
        use_adjusted_price=use_adjusted_price,
        lookback=port_lookback,
        cfg_items=tuple(sorted(cfg_bb_active.items())),
        periods_items=tuple(PERIODS.items()),
        cash_init=cash_init,
        commission=commission,
        top_n=port_top_n,
        max_w=port_max_w,
        liq_drop_pct=port_liq_drop,
        _mkt=mkt,
        _logs=port_logs,
    )
    st.markdown("### 〰️ Ba kiểu giá đi trong dải Bollinger")
    st.markdown(
        """
        <div class="flow-grid">
            <div class="flow-step"><b>1. Dải bó hẹp</b>Biến động thấp. Sắp có cú đi mạnh, nhưng chưa biết lên hay xuống.</div>
            <div class="flow-step good"><b>2. Dao động giữa hai dải</b>Mua gần dải dưới, bán ở dải trên. Đây là lúc chiến lược của nhóm có lợi thế.</div>
            <div class="flow-step warn"><b>3. Bám dải trên</b>Giá tăng mạnh và chạy tiếp. Bán ở dải trên thành bán sớm, nên BB thuần hay thua mua và giữ.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # Lệnh bán ở dải trên mà sau đó giá còn chạy xa nhất, trong nhóm mã đối chứng kỳ Testing
    bench_runs = {}
    if is_notebook_cfg:
        for tk, prm in NOTEBOOK_BB_SINGLE.items():
            run_tk = run_single_on_period(panel[tk], prm, *PERIODS["Testing"], cash_init, commission, strat="BB")
            run_tk["bands"] = compute_bollinger_bands(panel[tk]["Close"], prm["bb_window"], prm["bb_std"])
            bench_runs[tk] = run_tk
        early = {tk: plot_early_exit(tk, r) for tk, r in bench_runs.items()}
        early = {tk: v for tk, v in early.items() if v}
        if early:
            tk_x = max(early, key=lambda t: early[t][1]["up"])
            fig_x, best_x = early[tk_x]
            ee1, ee2 = st.columns([1.45, 1.0])
            with ee1:
                show_fig(fig_x, width="stretch")
            with ee2:
                st.markdown(
                    f"""
                    <div class="callout-warn">
                        <b>Bán sớm khi giá bám dải trên (Riding Upper Band)</b><br>
                        • Chiến lược hợp với lúc giá dao động giữa hai dải: mua gần dải dưới, bán ở dải trên.<br>
                        • Khi giá bám dải trên để tăng tiếp, lệnh bán trở thành bán sớm. {tk_x} bị bán ngày {best_x['ExitTime']:%d/%m/%Y}, sau đó giá tăng thêm {best_x['up']:.1f}% trong vòng 20 phiên.<br>
                        • Không phải mã nào cũng vậy. Tab 4 có bảng tách phần tăng giá bị bỏ lỡ của từng mã.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


    st.markdown(f"### ❓ Sách ghi ADX > 25 là xu hướng mạnh, sao nhóm dùng {adx_thr_port:g}?")
    thr_df = compare_adx_thresholds(
        source_key=source_label,
        use_adjusted_price=use_adjusted_price,
        lookback=port_lookback,
        cfg_items=tuple(sorted(cfg_bb_active.items())),
        thresholds=tuple(sorted({20.0, 25.0, 35.0, 45.0, 55.0, adx_thr_port})) + (float("inf"),),
        periods_items=tuple(PERIODS.items()),
        cash_init=cash_init,
        commission=commission,
        top_n=port_top_n,
        max_w=port_max_w,
        liq_drop_pct=port_liq_drop,
        _mkt=mkt,
    )
    ad1, ad2 = st.columns([1.0, 1.35])
    with ad1:
        is_cur = [v == f"{adx_thr_port:g}" for v in thr_df["Ngưỡng ADX"]]
        fig_thr = go.Figure(go.Bar(
            x=thr_df["Ngưỡng ADX"], y=thr_df["Lãi Validation [%]"], marker_color=["#0284c7" if c else "#cbd5e1" for c in is_cur],
            text=[f"{v:+.1f}%" for v in thr_df["Lãi Validation [%]"]], textposition="outside",
            hovertemplate="Ngưỡng %{x}: <b>%{y:.2f}%</b><extra></extra>",
        ))
        fig_thr.update_layout(
            title="Lãi/lỗ kỳ Validation theo ngưỡng ADX", height=330, template="plotly_white",
            xaxis=dict(type="category", title="Ngưỡng ADX"), yaxis=dict(title="%"), margin=dict(l=45, r=15, t=50, b=45),
        )
        fig_thr.update_yaxes(range=[min(0, thr_df["Lãi Validation [%]"].min()) * 1.2 - 1, max(0, thr_df["Lãi Validation [%]"].max()) * 1.2 + 1])
        show_fig(fig_thr, width="stretch")
    with ad2:
        thr_cols = ["Ngưỡng ADX", "Lượt loại mua", "Lượt buộc bán"] + [f"Lãi {p} [%]" for p in PERIODS] + ["MaxDD Validation [%]"]
        short = {"Ngưỡng ADX": "ADX", "Lượt loại mua": "Chặn", "Lượt buộc bán": "Ép bán", "MaxDD Validation [%]": "MaxDD Val.", **{f"Lãi {p} [%]": p for p in PERIODS}}
        st.dataframe(
            thr_df[thr_cols].style.format({c: "{:+.2f}" for c in thr_cols if "%" in c}).map(color_sign, subset=[f"Lãi {p} [%]" for p in PERIODS]),
            width="stretch", hide_index=True, column_config=short,
        )
        st.caption("Chặn = số lượt loại khỏi danh sách mua, Ép bán = số lượt buộc bán. Các cột kỳ là lãi/lỗ (%), MaxDD Val. là mức giảm sâu nhất năm 2022 (%).")
        cur, book, off = thr_df[is_cur].iloc[0], thr_df[thr_df["Ngưỡng ADX"] == "25"].iloc[0], thr_df.iloc[-1]
        st.markdown(
            f"""
            <div class="callout-card">
                • Mốc 25 trong sách trả lời "có xu hướng mạnh không". Ở đây ADX là cầu dao, chỉ ngắt khi giá giảm rất mạnh.<br>
                • Ngưỡng 25 can thiệp {book['Lượt loại mua'] + book['Lượt buộc bán']} lượt, ngưỡng {adx_thr_port:g} can thiệp {cur['Lượt loại mua'] + cur['Lượt buộc bán']} lượt.<br>
                • Kỳ Validation: ngưỡng 25 {fmt_pct(book['Lãi Validation [%]'])}, ngưỡng {adx_thr_port:g} {fmt_pct(cur['Lãi Validation [%]'])}, tắt ADX {fmt_pct(off['Lãi Validation [%]'])}.<br>
                • Lưu ý: ngưỡng được chọn bằng chính Training và Validation, nên hai kỳ này đẹp hơn thực tế.
            </div>
            """,
            unsafe_allow_html=True,
        )
    if float(cfg_bb_active["w_bb"]) == 1.0:
        st.caption("Trọng số w_bb = 1: thứ tự ưu tiên chỉ dựa vào %B (giá càng gần dải dưới càng được ưu tiên). ADX và ±DI chỉ làm nhiệm vụ chặn, không tham gia chấm điểm.")

    with st.expander("📖 Công thức chi tiết"):
        st.markdown(
            """
            1. **Dải Bollinger Bands (`BB`):** `Middle = SMA(n)`, `Upper/Lower = Middle ± k·σ` (độ lệch chuẩn tổng thể `ddof=0`), `%B = (Close − Lower) / (Upper − Lower)`.
            2. **Tín hiệu đơn mã (`Long Only`):**
               - **BB thuần:** Mua khi `Close` cắt **lên** dải dưới; Bán khi `Close` cắt **lên** dải trên (khớp giá mở cửa `t+1`).
               - **BB + ADX:** Khóa lệnh mua và bán cắt lỗ ngay khi có *xu hướng giảm mạnh* (`ADX(14) ≥ adx_threshold` và `−DI > +DI`).
            3. **Chọn danh mục Top N cuối mỗi tháng (trên 99 mã HOSE):**
               - **Điều kiện lọc:** Đủ lịch sử lợi suất, không nằm trong `20%` thanh khoản thấp nhất, giá vừa hồi khỏi đáy (`0 < %B < 0.5`) và không giảm mạnh theo ADX.
               - **Chấm điểm xếp hạng:** `Điểm = w_bb × hạng(1 − %B) + (1 − w_bb) × hạng(+DI − −DI)`.
               - **Giữ mã mạnh để giảm phí:** Mã đang nắm giữ chỉ bán khi chạm dải trên (`%B ≥ 1`) hoặc rơi vào xu hướng giảm mạnh; chỉ các vị trí trống mới bù thêm mã mới điểm cao nhất.
            4. **Phân bổ vốn Minimum Variance:** Ước lượng ma trận hiệp phương sai thu nhỏ **Ledoit–Wolf** (60 phiên) và giải bài toán phương sai danh mục nhỏ nhất bằng **SLSQP** với trần `30%/mã`, phần dư giữ tiền mặt.
            5. **Đối chứng công bằng với RSI + MACD:** Cùng khung lọc thanh khoản, Top N, giữ mã, Minimum Variance và phí giao dịch — chỉ thay bộ phát tín hiệu bằng `50 ≤ RSI ≤ 80` và `MACD_hist > 0`.
            """
        )

    st.markdown("### 🏁 Kết quả nhanh kỳ Testing")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("BB+ADX Min Variance", fmt_pct(r_bb))
    k2.metric("VNINDEX", fmt_pct(r_vni))
    k3.metric("Sharpe BB+ADX", fmt_num(sh_bb, 2))
    k4.metric("Giảm sâu nhất BB+ADX", fmt_pct(dd_bb))
    st.caption("Cách chọn mã và chia vốn từng tháng ở tab 2, phần đánh giá đầy đủ ở tab 3.")


# ------------------------------------------------------------
# TAB 3: HIỆU QUẢ (BƯỚC 5) – PHẦN KẾT QUẢ
# ------------------------------------------------------------
with tab_perf:
    # Chuẩn bị kết quả Walk-Forward để đồng bộ cả Tab 3 và file Excel xuất ra
    default_wfo_res = evaluate_wfo_schedule(
        source_key=source_label,
        use_adjusted_price=use_adjusted_price,
        lookback=port_lookback,
        cash_init=cash_init,
        commission=commission,
        top_n=port_top_n,
        max_w=port_max_w,
        liq_drop_pct=port_liq_drop,
        _mkt=mkt,
        rf_annual=rf_annual,
        fold_items=freeze_folds(NOTEBOOK_WFO_CFGS),
        _vnindex=vnindex,
    )
    active_wfo_res = st.session_state.get("wfo_port_result", default_wfo_res)

    capm_rows = []
    for pname in PERIODS:
        for lbl in (LABEL_BB, LABEL_EW, LABEL_RM, LABEL_VNI):
            eq_c = None if lbl == LABEL_VNI else port_curves[(pname, lbl)]
            capm_rows.append({"Kỳ": pname, "Chiến lược": lbl, **capm_stats(eq_c, vnindex, PERIODS[pname], cash_init, rf_annual)})
    for lbl in (LABEL_BB, LABEL_RM):
        eq_c = active_wfo_res["chains"][lbl]
        capm_rows.append({"Kỳ": "Walk-forward 18 tháng", "Chiến lược": lbl, **capm_stats(eq_c, vnindex, (eq_c.index[0], eq_c.index[-1]), cash_init, rf_annual)})
    capm_df = pd.DataFrame(capm_rows)
    capm_bb = capm_df[capm_df["Chiến lược"] == LABEL_BB].set_index("Kỳ")

    st.markdown(f"### 📏 Bước 5: Đo hiệu quả – Kỳ Testing ({PERIODS['Testing'][0]} → {PERIODS['Testing'][1]})")
    c1, c2, c3 = st.columns(3)
    c1.metric("BB+ADX Min Variance", fmt_pct(r_bb), f"{r_bb - r_vni:+.2f} điểm % so với VNINDEX")
    c2.metric("BB+ADX Chia đều", fmt_pct(r_ew), f"{r_ew - r_vni:+.2f} điểm % so với VNINDEX")
    c3.metric("RSI+MACD (đối chứng)", fmt_pct(r_rm), f"{r_rm - r_vni:+.2f} điểm % so với VNINDEX")
    c4, c5, c6 = st.columns(3)
    c4.metric("Sharpe / Vòng quay mỗi tháng", f"{fmt_num(sh_bb, 2)} / {to_bb:.0f}%", f"RSI+MACD quay {to_rm:.0f}%/tháng", delta_color="off")
    c5.metric("Beta (VNINDEX = 1)", fmt_num(capm_bb.loc["Testing", "Beta"], 2), "dao động mạnh hơn thị trường" if capm_bb.loc["Testing", "Beta"] > 1 else "dao động nhẹ hơn thị trường", delta_color="off")
    c6.metric("Alpha Jensen (%/năm)", f"{capm_bb.loc['Testing', 'Alpha Jensen [%/năm]']:+.2f}", f"p-value {capm_bb.loc['Testing', 'p-value']:.2f}" + (" (chưa có ý nghĩa)" if capm_bb.loc["Testing", "p-value"] >= 0.05 else " (có ý nghĩa)"), delta_color="off")

    # Biểu đồ tổng quan cho phép chọn kỳ
    col_p, col_note = st.columns([1.2, 2.8])
    with col_p:
        view_period = st.radio(
            "Chọn giai đoạn hiển thị:",
            ["Testing", "Validation", "Training"],
            horizontal=True,
            key="ov_period",
        )
    with col_note:
        st.caption(
            f"**Tham số đang chạy:** BB+ADX = `{cfg_bb_active}`  |  RSI+MACD = `{cfg_rm_active}`  "
            "(chỉnh hoặc quét lại ở cuối tab này)."
        )

    eq_dict = {lbl: port_curves[(view_period, lbl)] for lbl in (LABEL_BB, LABEL_EW, LABEL_RM, LABEL_VNI)}
    show_fig(
        plot_equity_and_dd(
            eq_dict,
            cash_init,
            title=f"Diễn biến giá trị danh mục & Drawdown – Kỳ {view_period} ({PERIODS[view_period][0]} → {PERIODS[view_period][1]})",
            colors=PALETTE,
        ),
        width="stretch",
    )

    # Chương 6: Sharpe, Treynor, Jensen + mặt phẳng rủi ro – lợi suất
    st.markdown("### ⚖️ Lãi do giỏi chọn mã hay do chịu rủi ro thị trường?")
    rr1, rr2 = st.columns([1.0, 1.0])
    with rr1:
        show_fig(
            plot_risk_return(capm_df[capm_df["Kỳ"] == view_period].set_index("Chiến lược"), rf_annual, f"Rủi ro và lợi suất – Kỳ {view_period}"),
            width="stretch",
        )
    with rr2:
        a_te, a_wf = capm_bb.loc["Testing"], capm_bb.loc["Walk-forward 18 tháng"]
        sig_any = min(a_te["p-value"], a_wf["p-value"]) < 0.05
        st.markdown(
            f"""
            <div class="callout-card">
                <b>Đọc nhanh cho BB+ADX Min Variance</b><br>
                • <b>Beta</b>: Training {capm_bb.loc['Training', 'Beta']:.2f}, Validation {capm_bb.loc['Validation', 'Beta']:.2f}, Testing {a_te['Beta']:.2f}. Beta trên 1 nghĩa là danh mục dao động mạnh hơn VNINDEX.<br>
                • <b>Alpha Testing</b>: {a_te['Alpha Jensen [%/năm]']:+.1f}%/năm, p-value {a_te['p-value']:.2f}.<br>
                • <b>Alpha walk-forward</b>: {a_wf['Alpha Jensen [%/năm]']:+.1f}%/năm, p-value {a_wf['p-value']:.2f}.
            </div>
            <div class="callout-warn">
                <b>Liên hệ thị trường hiệu quả (EMH dạng yếu)</b><br>
                {'Có alpha đạt mức ý nghĩa 5% ngoài mẫu, là bằng chứng ban đầu chống lại EMH dạng yếu trên bộ dữ liệu này.' if sig_any else
                 'Alpha ngoài mẫu chưa đạt mức ý nghĩa 5%. Danh mục có lúc thắng VNINDEX, nhưng chưa đủ bằng chứng để nói phân tích kỹ thuật thắng được thị trường, tức là chưa bác bỏ được EMH dạng yếu.'}
                Mua bán nhiều cũng làm tăng chi phí: vòng quay {fmt_pct(to_bb, signed=False)}/tháng.
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.dataframe(
        capm_df.style.format({
            "Beta": "{:.2f}", "Sharpe": "{:.2f}", "Treynor": "{:.3f}", "Alpha Jensen [%/năm]": "{:+.2f}", "t-stat": "{:.2f}",
            "p-value": "{:.3f}", "Information Ratio": "{:.2f}", "R²": "{:.2f}", "Lãi TB [%/năm]": "{:+.2f}", "Biến động [%/năm]": "{:.2f}",
        }, na_rep="—"),
        width="stretch", hide_index=True,
    )
    st.caption(
        "Hồi quy theo ngày với VNINDEX. Alpha được coi là có ý nghĩa khi p-value dưới 0,05. "
        "Treynor âm thì không dùng để xếp hạng. Training là kỳ dùng để chọn tham số nên không tính là bằng chứng. "
        "Bảng này tính cả phiên đầu kỳ của VNINDEX để so cùng ngày với danh mục, nên Sharpe của VNINDEX khác bảng tổng hợp bên dưới (bảng đó mua VNINDEX ở giá đóng cửa phiên đầu, như notebook)."
    )

    # Bảng tổng hợp 3 kỳ
    st.markdown("### 📋 Bảng tổng hợp hiệu quả cả 3 kỳ")
    st.dataframe(
        port_summary_df.style.format({
            "Equity Final": "{:,.0f}", "Total Return [%]": "{:+.2f}", "CAGR [%]": "{:+.2f}", "Max. Drawdown [%]": "{:.2f}",
            "Volatility (Ann.) [%]": "{:.2f}", "Vòng quay TB/tháng [%]": "{:.2f}", "Sharpe Ratio": "{:.2f}", "Sortino Ratio": "{:.2f}",
        }, na_rep="—").map(color_sign, subset=["Total Return [%]", "CAGR [%]"]),
        width="stretch", hide_index=True,
    )

    # Kết luận nhanh hai chiều (tự động từ số liệu đang chạy)
    beat_vni_test = r_bb > r_vni
    val_tbl = port_summary_df[port_summary_df["Kỳ"] == "Validation"].set_index("Chiến lược")
    r_bb_v, r_vni_v = val_tbl.loc[LABEL_BB, "Total Return [%]"], val_tbl.loc[LABEL_VNI, "Total Return [%]"]

    cl1, cl2 = st.columns(2)
    with cl1:
        st.markdown(
            f"""
            <div class="callout-card">
                <b>✅ Điểm mạnh nổi bật của BB + ADX Top {port_top_n}:</b><br>
                • <b>Kiểm soát rủi ro tốt hơn trong năm giảm mạnh (Validation):</b> {LABEL_BB} đạt <b>{fmt_pct(r_bb_v)}</b> vs VNINDEX <b>{fmt_pct(r_vni_v)}</b>.<br>
                • <b>Vượt thị trường ở Testing:</b> <b>{fmt_pct(r_bb)}</b> vs VNINDEX <b>{fmt_pct(r_vni)}</b> ({'thắng' if beat_vni_test else 'thua'} thị trường).<br>
                • <b>Tiết kiệm chi phí đảo danh mục:</b> vòng quay TB <b>{fmt_pct(to_bb, signed=False)}/tháng</b> thấp hơn đáng kể so với RSI+MACD (<b>{fmt_pct(to_rm, signed=False)}/tháng</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cl2:
        st.markdown(
            f"""
            <div class="callout-warn">
                <b>⚠️ Lưu ý phương pháp luận khi trình bày:</b><br>
                • <b>Bollinger Bands thuần trên 1 mã</b> thường thua Buy &amp; Hold trong xu hướng tăng do bán sớm khi chạm dải trên (xem tab 4).<br>
                • <b>Tỷ trọng Min Variance vs Chia đều (Testing):</b> {fmt_pct(r_bb)} (MaxDD {fmt_pct(dd_bb)}) so với Chia đều {fmt_pct(r_ew)} (MaxDD {fmt_pct(test_tbl.loc[LABEL_EW, 'Max. Drawdown [%]'])}).<br>
                • <b>Hạn chế thực tế VN:</b> chưa mô phỏng lô 100 cp, T+2.5, biên độ trần/sàn và có thể tồn tại <i>survivorship bias</i>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Nút xuất Excel nhanh ở Tổng quan
    excel_overview = build_excel_bytes({
        "TongHop_DanhMuc": (port_summary_df, False),
        "Ch6_CAPM": (capm_df, False),
        "ADX_Sensitivity": (thr_df, False),
        "WFO_18Thang_Summary": (active_wfo_res["sum_df"], True),
        "WFO_TungFold_Return": (active_wfo_res["ret_df"], True),
        "WFO_ThamSo": (active_wfo_res["cfgs"], False),
        "Weights_Training": (port_logs.get(("Training", LABEL_BB), pd.DataFrame()), False),
        "Weights_Validation": (port_logs.get(("Validation", LABEL_BB), pd.DataFrame()), False),
        "Weights_Testing": (port_logs.get(("Testing", LABEL_BB), pd.DataFrame()), False),
        "Grid_BBADX": (st.session_state.get("port_grid_bb_df", pd.DataFrame()), False),
        "Grid_RSIMACD": (st.session_state.get("port_grid_rm_df", pd.DataFrame()), False),
    })
    st.download_button(
        label="📥 Tải báo cáo Excel tổng hợp danh mục (.xlsx)",
        data=excel_overview,
        file_name="BaoCao_DanhMuc_BB_ADX_HOSE.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


# ------------------------------------------------------------
# TAB 3 (TIẾP): TINH CHỈNH THAM SỐ & GRID SEARCH
# ------------------------------------------------------------
with tab_perf:
    st.divider()
    st.markdown("### 🎛️ Tinh chỉnh trực tiếp bộ tham số Danh mục BB + ADX")
    with st.form("custom_port_form"):
        fc1, fc2, fc3, fc4 = st.columns(4)
        p_win = fc1.select_slider("bb_window (phiên)", options=[10, 14, 18, 20, 22, 24, 26, 30, 40], value=int(cfg_bb_active["bb_window"]))
        p_std = fc2.select_slider("bb_std (hệ số k)", options=[0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5], value=float(cfg_bb_active["bb_std"]))
        p_adx = fc3.select_slider("adx_threshold (ngưỡng ADX)", options=[15, 20, 25, 30, 35, 40, 45, 50, 55, 60], value=int(cfg_bb_active["adx_threshold"]))
        p_wbb = fc4.select_slider("w_bb (trọng số %B vs DI)", options=[0.0, 0.25, 0.5, 0.75, 1.0], value=float(cfg_bb_active["w_bb"]))
        apply_btn = st.form_submit_button("✅ Áp dụng bộ tham số này cho toàn bộ app", type="primary")
        if apply_btn:
            st.session_state["cfg_bb_port"] = {
                "bb_window": int(p_win),
                "bb_std": float(p_std),
                "adx_threshold": int(p_adx),
                "w_bb": float(p_wbb),
            }
            st.rerun()

    st.divider()
    st.markdown("### 🔍 Tối ưu hóa tự động (Full Grid Search)")
    st.caption(
        "Quy tắc chọn đồng nhất với notebook: thử mọi tổ hợp trong lưới và chọn bộ có "
        "**`Điểm chọn = min(Sharpe Training, Sharpe Validation)`** cao nhất (Testing giữ nguyên ngoài mẫu)."
    )

    gc1, gc2, gc3, gc4 = st.columns(4)
    g_wins = gc1.multiselect("Lưới bb_window", [14, 20, 26, 30], default=DEFAULT_PORT_GRID["bb_window"])
    g_stds = gc2.multiselect("Lưới bb_std", [1.0, 1.5, 2.0, 2.5], default=DEFAULT_PORT_GRID["bb_std"])
    g_adxs = gc3.multiselect("Lưới adx_threshold", [25, 35, 45, 55], default=DEFAULT_PORT_GRID["adx_threshold"])
    g_wbbs = gc4.multiselect("Lưới w_bb", [0.0, 0.5, 1.0], default=DEFAULT_PORT_GRID["w_bb"])
    total_bb_combos = len(g_wins) * len(g_stds) * len(g_adxs) * len(g_wbbs)
    run_rm_too = st.checkbox("Chạy thêm lưới đối chứng RSI + MACD (12 tổ hợp)", value=True)

    if st.button(f"🚀 Chạy Grid Search trực tiếp ({total_bb_combos} tổ hợp BB+ADX" + (" + 12 RSI+MACD)" if run_rm_too else ")"), disabled=(total_bb_combos == 0)):
        grid_bb = {"bb_window": g_wins, "bb_std": g_stds, "adx_threshold": g_adxs, "w_bb": g_wbbs}
        prog = st.progress(0.0, text="Đang quét lưới BB + ADX...")
        t0 = time.time()
        best_bb, df_bb = run_portfolio_grid_search(
            mkt, grid_bb, PERIODS["Training"], PERIODS["Validation"],
            cash_init, commission, port_top_n, port_max_w, port_liq_drop,
            progress_cb=lambda frac, i, tot: prog.progress(frac * (0.75 if run_rm_too else 1.0), text=f"BB+ADX: {i}/{tot} tổ hợp..."),
        )
        st.session_state["port_grid_bb_df"] = df_bb
        st.session_state["port_grid_bb_space"] = {k: sorted(v) for k, v in grid_bb.items()}
        st.session_state["cfg_bb_port"] = best_bb
        if run_rm_too:
            best_rm, df_rm = run_portfolio_grid_search(
                mkt, DEFAULT_RM_GRID, PERIODS["Training"], PERIODS["Validation"],
                cash_init, commission, port_top_n, port_max_w, port_liq_drop,
                progress_cb=lambda frac, i, tot: prog.progress(0.75 + 0.25 * frac, text=f"RSI+MACD: {i}/{tot} tổ hợp..."),
            )
            st.session_state["port_grid_rm_df"] = df_rm
            st.session_state["cfg_rm_port"] = best_rm
        prog.empty()
        st.success(f"Hoàn tất tối ưu hóa trong {time.time() - t0:.1f} giây! Đã cập nhật bộ tham số tốt nhất: BB+ADX = `{best_bb}`.")
        st.rerun()

    if "port_grid_bb_df" in st.session_state:
        df_bb_res = st.session_state["port_grid_bb_df"]
        best_row = df_bb_res.iloc[0]
        edge_w = edge_params(cfg_bb_active, st.session_state["port_grid_bb_space"])
        st.info(
            f"**Kết quả Grid Search BB+ADX:** Tốt nhất = `{cfg_bb_active}` | "
            f"Sharpe Training = **{best_row['Sharpe Training']:.3f}** | Sharpe Validation = **{best_row['Sharpe Validation']:.3f}** | "
            f"Điểm chọn = **{best_row['Điểm chọn']:.3f}** | Tham số chạm biên lưới: `{edge_w or 'không có'}`."
        )
        gt1, gt2 = st.tabs(["Bảng BB+ADX Grid", "Bảng RSI+MACD Grid"])
        with gt1:
            st.dataframe(df_bb_res.style.format({
                "Sharpe Training": "{:.3f}", "Sharpe Validation": "{:.3f}", "Điểm chọn": "{:.3f}",
                "Return Training [%]": "{:+.2f}", "Return Validation [%]": "{:+.2f}", "MaxDD Validation [%]": "{:.2f}",
            }), width="stretch", hide_index=True)
            # Biểu đồ cột top 10 tổ hợp
            top10 = df_bb_res.head(12).copy()
            top10["Cấu hình"] = top10.apply(lambda r: f"w{int(r.bb_window)}_k{r.bb_std:g}_adx{int(r.adx_threshold)}_wb{r.w_bb:g}", axis=1)
            fig_gs = go.Figure()
            fig_gs.add_trace(go.Bar(x=top10["Cấu hình"], y=top10["Sharpe Training"], name="Sharpe Training", marker_color="#0284c7"))
            fig_gs.add_trace(go.Bar(x=top10["Cấu hình"], y=top10["Sharpe Validation"], name="Sharpe Validation", marker_color="#f59e0b"))
            fig_gs.add_trace(go.Scatter(x=top10["Cấu hình"], y=top10["Điểm chọn"], name="min(Train, Valid)", mode="lines+markers", line=dict(color="#dc2626", width=2.2)))
            fig_gs.update_layout(
                title="Top 12 tổ hợp BB+ADX theo Điểm chọn = min(Sharpe Train, Sharpe Valid)",
                barmode="group",
                height=420,
                template="plotly_white",
                legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5),
                margin=dict(l=45, r=20, t=55, b=105),
            )
            show_fig(fig_gs, width="stretch")
        with gt2:
            if "port_grid_rm_df" in st.session_state:
                st.dataframe(st.session_state["port_grid_rm_df"], width="stretch", hide_index=True)
            else:
                st.caption("Chưa chạy lưới đối chứng RSI+MACD ở lần bấm gần nhất.")


# ------------------------------------------------------------
# TAB 2: PHÂN BỔ VỐN & ĐƯỜNG BIÊN HIỆU QUẢ
# ------------------------------------------------------------
with tab_alloc:
    if story:
        st.markdown(f"### 🔍 Soi từng tháng: {len(stock_tickers)} mã được lọc thế nào?")
        busiest = max(range(len(story)), key=lambda i: len(story[i]["blocked"]) + len(story[i]["forced"]))
        pick_i = st.select_slider(
            "Kéo để xem từng tháng (mở sẵn tháng ADX can thiệp nhiều nhất):",
            options=range(len(story)),
            value=busiest,
            format_func=lambda i: f"{story[i]['day']:%m/%Y}",
        )
        item = story[pick_i]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Giữ tiếp", len(item["kept"]))
        m2.metric("Mua mới", len(item["new"]))
        m3.metric("Bán chốt lời", len(item["taken"]))
        m4.metric("ADX buộc bán", len(item["forced"]))
        m5.metric("ADX chặn mua", len(item["blocked"]))
        m6.metric("Tiền mặt", f"{abs(item['cash']):.0f}%")
        names_m = item["table"].index
        fig_ef = plot_efficient_frontier(mkt, item["day"], names_m, port_max_w)
        fn1, fn2 = st.columns(2)
        with fn1:
            show_fig(plot_filter_funnel(item, port_liq_drop, adx_thr_port), width="stretch")
            st.markdown(
                f"""
                <div class="callout-warn adx">
                    <b>⛔ ADX đã làm gì trong tháng này?</b><br>
                    • Loại khỏi danh sách mua ({len(item['blocked'])}): {', '.join(item['blocked']) or 'không có mã nào'}<br>
                    • Buộc bán mã đang giữ ({len(item['forced'])}): {', '.join(item['forced']) or 'không có mã nào'}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with fn2:
            if fig_ef is None:
                st.info(f"Tháng này chỉ có {len(names_m)} mã. Với trần {port_max_w_pct}%/mã thì chỉ có một cách chia vốn, nên không vẽ được đường biên hiệu quả.")
            else:
                show_fig(fig_ef, width="stretch")
                st.caption(
                    f"Ngôi sao đỏ (Minimum Variance) là điểm ít rủi ro nhất, nằm ngoài cùng bên trái; đây là cách nhóm chia vốn. "
                    f"Tính trên {port_lookback} phiên trước ngày tín hiệu. Trục lãi là quá khứ, không phải dự báo, nên nhóm không chọn tỷ trọng theo lãi."
                )

        wt1, wt2 = st.columns(2)
        with wt1:
            st.markdown("**Danh mục của tháng**")
            pick_tbl = item["table"].rename(columns={"weight": "Tỷ trọng [%]"}).rename_axis("Mã").reset_index()
            pick_tbl.insert(1, "Lệnh", ["Tỷ trọng 0%" if w < 1e-4 else "Giữ tiếp" if tk in item["kept"] else "Mua mới" for tk, w in zip(pick_tbl["Mã"], pick_tbl["Tỷ trọng [%]"])])
            st.dataframe(
                pick_tbl.style.format({"%B": "{:.2f}", "ADX(14)": "{:.1f}", "Tỷ trọng [%]": "{:.1f}"}),
                width="stretch", hide_index=True,
            )
            st.caption(f"Khớp lệnh giá mở cửa ngày {item['fill_day']:%d/%m/%Y}. Tiền mặt: {item['cash']:.1f}%.")

        with wt2:
            fig_w = go.Figure()
            fig_w.add_trace(go.Bar(x=list(names_m), y=item["table"]["weight"], name="Minimum Variance", marker_color="#0284c7"))
            fig_w.add_trace(go.Bar(x=list(names_m), y=portfolio_weights(mkt, item["day"], names_m, equal=True, max_w=port_max_w) * 100.0, name="Chia đều", marker_color="#10b981"))
            fig_w.update_layout(title="Tỷ trọng: Minimum Variance và Chia đều (%)", barmode="group", height=330, template="plotly_white",
                                legend=dict(orientation="h", yanchor="top", y=-0.15, x=0), margin=dict(l=40, r=15, t=50, b=60))
            show_fig(fig_w, width="stretch")

        with st.expander("🔎 Bảng chấm điểm các mã đạt lọc trong tháng"):
            st.dataframe(item["detail"].round(3), width="stretch")

        look = list(dict.fromkeys(item["forced"] + item["blocked"] + item["kept"] + item["new"]))
        if look:
            tag = lambda tk: "ADX buộc bán" if tk in item["forced"] else "ADX chặn mua" if tk in item["blocked"] else "giữ tiếp" if tk in item["kept"] else "mua mới"
            tk_m = st.selectbox("Soi đồ thị một mã quanh ngày ra tín hiệu:", look, format_func=lambda tk: f"{tk} ({tag(tk)})")
            pos_m = panel[tk_m].index.get_indexer([item["day"]], method="ffill")[0]
            win_m = panel[tk_m].index[max(0, pos_m - 70): pos_m + 30]
            show_fig(
                plot_stock_chart(
                    f"{tk_m}: {tag(tk_m)} – tín hiệu cuối ngày {item['day']:%d/%m/%Y}", panel[tk_m].loc[win_m],
                    compute_bollinger_bands(panel[tk_m]["Close"], cfg_bb_active["bb_window"], cfg_bb_active["bb_std"]).loc[win_m],
                    compute_adx(panel[tk_m]).loc[win_m], adx_thr_port, shade=True,
                    blocked_days=[item["day"]] if tk_m in item["blocked"] else [], sig_day=item["day"],
                ),
                width="stretch",
            )
            st.caption("Đường tím là ngày ra tín hiệu. Phần bên phải là diễn biến sau đó, mô hình không biết trước.")

        show_fig(plot_adx_timeline(story), width="stretch")
        adx_sum = [
            f"**{pname}**: loại {sum(len(it['blocked']) for it in story if it['period'] == pname)} lượt, "
            f"buộc bán {sum(len(it['forced']) for it in story if it['period'] == pname)} lượt"
            for pname in PERIODS
        ]
        st.caption("Cộng theo kỳ: " + "; ".join(adx_sum) + ".")

    st.divider()
    st.markdown("### 🍰 Phân bổ danh mục & Nhật ký tái cân bằng hằng tháng")
    alloc_period = st.selectbox("Chọn kỳ xem phân bổ:", ["Testing", "Validation", "Training"], key="alloc_period")
    alloc_strat = st.selectbox("Chọn chiến lược:", [LABEL_BB, LABEL_EW, LABEL_RM], key="alloc_strat")
    lg_df = port_logs.get((alloc_period, alloc_strat), pd.DataFrame())

    if lg_df.empty:
        st.warning("Không có lần tái cân bằng nào trong kỳ đã chọn.")
    else:
        meta_cols = ["Ngày tín hiệu", "Ngày khớp", "Tiền mặt", "Vòng quay"]
        ticker_cols = [c for c in lg_df.columns if c not in meta_cols]
        w_ts = lg_df.set_index("Ngày khớp")[ticker_cols + ["Tiền mặt"]].fillna(0.0) * 100.0

        a1, a2 = st.columns([1.45, 1.0])
        with a1:
            view_w = st.radio("Góc nhìn:", ["Từng mã", "Cổ phiếu và tiền mặt"], horizontal=True, key="alloc_view")
            area = w_ts if view_w == "Từng mã" else pd.DataFrame({"Cổ phiếu": w_ts[ticker_cols].sum(axis=1), "Tiền mặt": w_ts["Tiền mặt"]})
            fig_area = go.Figure()
            for col in area.columns:
                if area[col].sum() <= 0:
                    continue
                fig_area.add_trace(
                    go.Scatter(
                        x=area.index, y=area[col], name=col, stackgroup="one", mode="lines",
                        line=dict(width=0.6),
                        hovertemplate="%{x|%Y-%m-%d} · " + col + ": <b>%{y:.1f}%</b><extra></extra>",
                    )
                )
            fig_area.update_layout(
                title=f"Cơ cấu tỷ trọng theo thời gian – {alloc_strat} ({alloc_period})",
                yaxis=dict(title="Tỷ trọng (%)", range=[0, 100.5]),
                height=420,
                hovermode="x unified",
                template="plotly_white",
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
                margin=dict(l=45, r=20, t=55, b=95),
            )
            show_fig(fig_area, width="stretch")

        with a2:
            fig_to = go.Figure()
            for lbl in (LABEL_BB, LABEL_RM):
                to_s = port_logs[(alloc_period, lbl)].set_index("Ngày khớp")["Vòng quay"] * 100.0
                fig_to.add_trace(go.Bar(
                    x=[f"{d:%m/%Y}" for d in to_s.index], y=to_s, marker_color=PALETTE[lbl],
                    name=f"{lbl.split(' ')[0]} (TB {to_s.mean():.0f}%)", hovertemplate="%{x}: <b>%{y:.1f}%</b><extra></extra>",
                ))
            fig_to.update_layout(
                title="Vòng quay vốn mỗi tháng (%)", yaxis_title="% vốn mua và bán", barmode="group", height=420,
                template="plotly_white", xaxis=dict(type="category"),
                legend=dict(orientation="h", yanchor="top", y=-0.25, x=0), margin=dict(l=45, r=20, t=55, b=95),
            )
            show_fig(fig_to, width="stretch")

        with st.expander("📄 Xem toàn bộ nhật ký tỷ trọng các tháng trong kỳ"):
            disp_lg = lg_df.copy()
            disp_lg["Ngày tín hiệu"] = pd.to_datetime(disp_lg["Ngày tín hiệu"]).dt.date
            disp_lg["Ngày khớp"] = pd.to_datetime(disp_lg["Ngày khớp"]).dt.date
            st.dataframe(disp_lg.dropna(axis=1, how="all").round(3), width="stretch", hide_index=True)


# ------------------------------------------------------------
# TAB 5: KIỂM ĐỊNH (WALK-FORWARD, PHÍ, NHÌN TƯƠNG LAI)
# ------------------------------------------------------------
with tab_check:
    st.markdown("### 🔄 Walk-Forward Optimization – Danh mục Top N (18 tháng ngoài mẫu)")
    st.caption(
        "Mỗi fold **chỉ dùng dữ liệu trước giai đoạn Testing** để chọn lại tham số: Training từ đầu `Training`, "
        "Validation là 6 tháng liền trước, Testing là 6 tháng kế tiếp (`07–12/2022`, `01–06/2023`, `07–12/2023`)."
    )

    is_custom_wfo = "wfo_port_result" in st.session_state
    if st.button("🔄 Quét lại Grid Search 3 folds từ đầu (1–2 phút)", type="primary" if not is_custom_wfo else "secondary"):
        prog = st.progress(0.0, text="Khởi chạy Walk-Forward...")
        t0 = time.time()
        reopt_cfgs = []
        n_folds = len(WFO_PORT_FOLDS)
        for idx_f, (v_start, t_start, t_end) in enumerate(WFO_PORT_FOLDS):
            v_ts, t_ts, e_ts = pd.Timestamp(v_start), pd.Timestamp(t_start), pd.Timestamp(t_end)
            fold_lbl = f"{t_ts:%m/%Y}–{e_ts:%m/%Y}"
            tr_p = (PERIODS["Training"][0], str((v_ts - pd.Timedelta(days=1)).date()))
            va_p = (str(v_ts.date()), str((t_ts - pd.Timedelta(days=1)).date()))

            prog.progress(idx_f / n_folds, text=f"Fold {idx_f+1}/{n_folds} ({fold_lbl}): Tối ưu BB+ADX...")
            best_bb_f, _ = run_portfolio_grid_search(
                mkt, DEFAULT_PORT_GRID, tr_p, va_p, cash_init, commission, port_top_n, port_max_w, port_liq_drop
            )
            prog.progress((idx_f + 0.55) / n_folds, text=f"Fold {idx_f+1}/{n_folds} ({fold_lbl}): Tối ưu RSI+MACD...")
            best_rm_f, _ = run_portfolio_grid_search(
                mkt, DEFAULT_RM_GRID, tr_p, va_p, cash_init, commission, port_top_n, port_max_w, port_liq_drop
            )
            reopt_cfgs.append(((v_start, t_start, t_end), best_bb_f, best_rm_f))

        prog.empty()
        wr_new = evaluate_wfo_schedule(
            source_label, use_adjusted_price, port_lookback, cash_init, commission,
            port_top_n, port_max_w, port_liq_drop, mkt, rf_annual, freeze_folds(reopt_cfgs), vnindex,
        )
        st.session_state["wfo_port_result"] = wr_new
        st.success(f"Hoàn tất tối ưu lại Walk-Forward 3 folds trong {time.time() - t0:.1f} giây!")
        st.rerun()

    wr = st.session_state.get("wfo_port_result", default_wfo_res)
    wfo_wins = int((wr["ret_df"][LABEL_BB] > wr["ret_df"][LABEL_VNI]).sum())
    st.caption(
        f"Trạng thái: **{'Đã quét lại trực tiếp theo cấu hình mới' if is_custom_wfo else 'Đang mô phỏng trực tiếp với bộ tham số tối ưu từng fold chuẩn Notebook'}** · "
        f"**{LABEL_BB}** thắng **VNINDEX** ở **{wfo_wins}/{len(wr['ret_df'])}** giai đoạn."
    )
    show_fig(
        plot_equity_and_dd(wr["chains"], cash_init, "Walk-Forward 18 tháng ngoài mẫu (07/2022–12/2023)", colors=PALETTE),
        width="stretch",
    )
    wc1, wc2 = st.columns(2)
    with wc1:
        st.markdown("**Lợi nhuận từng giai đoạn Testing (%)**")
        st.dataframe(wr["ret_df"].round(2), width="stretch")
    with wc2:
        st.markdown("**Tổng hợp nối chuỗi 18 tháng**")
        st.dataframe(wr["sum_df"].round(2), width="stretch")
    st.markdown("**Bộ tham số được chọn ở mỗi giai đoạn**")
    st.dataframe(wr["cfgs"], width="stretch", hide_index=True)

    st.divider()
    ck1, ck2 = st.columns([1.25, 1.0])

    with ck1:
        st.markdown("### 💸 Độ nhạy với phí giao dịch (Testing)")
        fee_df = cached_fee_sensitivity(
            source_key=source_label,
            use_adjusted_price=use_adjusted_price,
            lookback=port_lookback,
            cfg_bb_items=tuple(sorted(cfg_bb_active.items())),
            cfg_rm_items=tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in cfg_rm_active.items())),
            test_period=PERIODS["Testing"],
            cash_init=cash_init,
            top_n=port_top_n,
            max_w=port_max_w,
            liq_drop_pct=port_liq_drop,
            _mkt=mkt,
            _vnindex=vnindex,
        )
        fig_fee = px.line(
            fee_df, x="Phí (%)", y="Total Return [%]", color="Chiến lược", markers=True,
            color_discrete_map=PALETTE, title="Total Return (%) kỳ Testing khi phí mỗi chiều tăng từ 0% → 0.5%",
            template="plotly_white",
        )
        fig_fee.update_layout(
            height=400,
            legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
            margin=dict(l=45, r=20, t=65, b=95),
        )
        show_fig(fig_fee, width="stretch")

    with ck2:
        st.markdown("### 🛡️ Kiểm thử chống nhìn tương lai (Look-Ahead Bias)")
        st.write(
            "Làm nhiễu ngẫu nhiên **toàn bộ giá và khối lượng sau ngày cắt**, dựng lại ma trận thị trường & hiệp phương sai "
            "rồi kiểm chứng Top N, tỷ trọng và equity **trước ngày cắt** có giữ nguyên tuyệt đối hay không."
        )
        cut_date = st.date_input("Chọn ngày cắt kiểm thử", pd.Timestamp("2021-12-30").date())
        if st.button("🧪 Chạy kiểm thử tính nhân quả (Causality Test)"):
            cut_ts = pd.Timestamp(cut_date)
            rng = np.random.default_rng(42)
            noisy_panel = {}
            for tk, d in panel.items():
                dn = d.copy()
                after = dn.index > cut_ts
                noise = np.exp(rng.normal(0, 0.05, len(dn)))
                for c in ("Open", "High", "Low", "Close"):
                    dn[c] = np.where(after, dn[c] * noise, dn[c])
                dn["Volume"] = np.where(after, dn["Volume"] * rng.uniform(0, 2, len(dn)), dn["Volume"])
                noisy_panel[tk] = dn

            sig_days = [t for t in mkt["MonthEnd"] if t <= cut_ts][-4:]
            snap = lambda m_obj: (
                [
                    portfolio_weights(
                        m_obj, t, select_top_with_details(m_obj, t, cfg, top_n=port_top_n, liq_drop_pct=port_liq_drop)[0],
                        equal=False, max_w=port_max_w,
                    ).round(10).to_dict()
                    for cfg in (cfg_bb_active, cfg_rm_active)
                    for t in sig_days
                ],
                portfolio_backtest(
                    m_obj, cfg_bb_active, PERIODS["Training"][0], cut_ts, cash_init, commission,
                    False, port_top_n, port_max_w, port_liq_drop,
                )[0].round(6).tolist(),
            )
            real_s = snap(mkt)
            noisy_mkt = build_market_from_panel(noisy_panel, adx_window=ADX_WINDOW, lookback=port_lookback)
            noisy_s = snap(noisy_mkt)
            if real_s == noisy_s:
                st.success(
                    f"✅ **ĐẠT!** Nhiễu toàn bộ dữ liệu sau `{cut_ts.date()}` KHÔNG làm đổi Top {port_top_n}, "
                    f"tỷ trọng ({len(sig_days)} ngày tín hiệu × 2 chiến lược) và equity trước ngày cắt."
                )
            else:
                st.error("❌ Phát hiện sai khác trước ngày cắt!")


# ------------------------------------------------------------
# TAB 4: PHÂN TÍCH ĐƠN MÃ (BB THUẦN, BB+ADX, GRID 234 & WFO)
# ------------------------------------------------------------
with tab_single:
    sc1, sc2, sc3, sc4 = st.columns([1.1, 0.9, 1.0, 1.0])
    default_idx = stock_tickers.index("ACB") if "ACB" in stock_tickers else 0
    sel_ticker = sc1.selectbox("Chọn mã cổ phiếu HOSE:", stock_tickers, index=default_idx)
    min_tr_train = sc2.number_input("MIN_TRADES (Training)", min_value=1, max_value=20, value=6)
    adx_thr_single = sc3.slider("Ngưỡng ADX (BB + ADX)", min_value=15, max_value=55, value=35, step=5)
    single_view_period = sc4.selectbox("Giai đoạn xem biểu đồ nến:", ["Testing", "Validation", "Training", "Toàn kỳ"], index=1, key="sv_p")

    df_tk = panel[sel_ticker]
    opt_res = single_full_grid_and_select(
        sel_ticker, df_tk, PERIODS["Training"], PERIODS["Validation"],
        cash_init, commission, min_trades_train=int(min_tr_train),
    )
    best_tr_p = opt_res["best_train"]
    grid_p = opt_res["final_params"]
    use_nb = is_notebook_cfg and int(min_tr_train) == 6
    final_p = NOTEBOOK_BB_SINGLE.get(sel_ticker, grid_p) if use_nb else grid_p
    adx_base_p = NOTEBOOK_BBADX_SINGLE.get(sel_ticker, final_p) if use_nb else final_p
    final_adx_p = {**adx_base_p, "adx_threshold": adx_thr_single}
    adx_label = f"BB + ADX ({adx_base_p['bb_window']}, {adx_base_p['bb_std']:g}, ADX≥{adx_thr_single})"
    def_p = {"bb_window": 20, "bb_std": 2.0}
    src_note = opt_res["note"]
    if use_nb and sel_ticker in NOTEBOOK_BB_SINGLE:
        src_note = (
            f"Đang dùng tham số của notebook (Hyperopt 100 lượt, kiểm tra lại trên Validation). "
            f"Quét đủ 234 tổ hợp trên app chọn BB({grid_p['bb_window']}, {grid_p['bb_std']:g})."
        )
    if use_nb and sel_ticker == "ACB":
        src_note += " Tương quan hạng trong notebook là 0.018 vì tính trên top-10 của 100 lượt Hyperopt."

    st.markdown(
        f"""
        <div class="callout-card">
            <b>Mã {sel_ticker} – Kết quả Full Grid Search (234/234 tổ hợp trên Training):</b>
            Tốt nhất Training = <b>BB({best_tr_p['bb_window']}, {best_tr_p['bb_std']:g})</b> &nbsp;|&nbsp;
            Chọn qua Validation (chống spike) = <b>BB({final_p['bb_window']}, {final_p['bb_std']:g})</b> &nbsp;|&nbsp;
            Tương quan hạng Spearman Train↔Valid (top-10 của lưới 234) = <b>{fmt_num(opt_res['rank_corr'], 3)}</b>.<br>
            <span class="small-note">{src_note}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Chạy 3 kỳ cho 3 biến thể + B&H
    s_rows = []
    single_runs: dict[tuple[str, str], dict[str, Any]] = {}
    for pname, (ps, pe) in PERIODS.items():
        r_def = run_single_on_period(df_tk, def_p, ps, pe, cash_init, commission, strat="BB")
        r_opt = run_single_on_period(df_tk, final_p, ps, pe, cash_init, commission, strat="BB")
        r_adx = run_single_on_period(df_tk, final_adx_p, ps, pe, cash_init, commission, strat="BBADX")
        single_runs[(pname, "BB mặc định")] = r_def
        single_runs[(pname, "BB tối ưu")] = r_opt
        single_runs[(pname, "BB + ADX")] = r_adx
        for lbl, m in (
            ("BB chuẩn (20, 2)", r_def["metrics"]),
            (f"BB tối ưu ({final_p['bb_window']}, {final_p['bb_std']:g})", r_opt["metrics"]),
            (adx_label, r_adx["metrics"]),
            (f"Buy & Hold ({sel_ticker})", r_opt["bh_metrics"]),
        ):
            s_rows.append({
                "Kỳ": pname, "Chiến lược": lbl,
                "Total Return [%]": m["Total Return [%]"],
                "Sharpe": m["Sharpe Ratio"],
                "MaxDD [%]": m["Max. Drawdown [%]"],
                "# Trades": m["# Trades"],
                "Win Rate [%]": m["Win Rate [%]"],
                "Exposure [%]": m["Exposure Time [%]"],
            })
    single_sum_df = pd.DataFrame(s_rows)

    # Biểu đồ nến + Bollinger Bands + ADX + Điểm mua/bán
    if single_view_period == "Toàn kỳ":
        chart_s, chart_e = str(df_tk.index[0].date()), str(df_tk.index[-1].date())
    else:
        chart_s, chart_e = PERIODS[single_view_period]

    strat_on_chart = st.radio(
        "Chiến lược hiển thị trên biểu đồ giá:",
        [f"BB tối ưu ({final_p['bb_window']}, {final_p['bb_std']:g})", adx_label, "BB chuẩn (20, 2)"],
        horizontal=True,
        index=1,
    )
    if "ADX" in strat_on_chart:
        p_chart, st_chart = final_adx_p, "BBADX"
    elif "chuẩn" in strat_on_chart:
        p_chart, st_chart = def_p, "BB"
    else:
        p_chart, st_chart = final_p, "BB"

    run_chart = run_single_on_period(df_tk, p_chart, chart_s, chart_e, cash_init, commission, strat=st_chart)
    px_c = run_chart["data"]
    hist_c = df_tk.loc[:pd.Timestamp(chart_e)]
    bb_c = compute_bollinger_bands(hist_c["Close"], p_chart["bb_window"], p_chart["bb_std"]).loc[px_c.index]
    adx_c = compute_adx(hist_c).loc[px_c.index]

    tr_df = run_chart["trades"]
    use_adx = st_chart == "BBADX"
    down_c = (adx_c["ADX"] >= adx_thr_single) & (adx_c["-DI"] > adx_c["+DI"])
    raw_c = find_position(hist_c, p_chart, strat="BB").loc[px_c.index]
    blocked_days = px_c.index[(raw_c == 1.0) & down_c] if use_adx else []
    show_fig(
        plot_stock_chart(
            f"{sel_ticker} – Giá, Bollinger Bands & Giao dịch ({single_view_period})", px_c, bb_c, adx_c, adx_thr_single,
            shade=use_adx, trades=tr_df, blocked_days=blocked_days,
        ),
        width="stretch",
    )
    if use_adx:
        n_forced = 0
        if not tr_df.empty:
            for exit_day in tr_df.loc[~tr_df["ClosedAtEnd"].astype(bool), "ExitTime"]:
                sig = px_c.index[px_c.index.get_loc(exit_day) - 1]
                n_forced += int(down_c[sig] and raw_c[sig] != -1.0)
        st.caption(
            f"⛔ {single_view_period}: ADX chặn {len(blocked_days)} tín hiệu mua và buộc bán {n_forced} lần. "
            "Vùng đỏ là lúc giá giảm mạnh (ADX vượt ngưỡng và −DI > +DI)."
        )

    st.markdown(f"**Bảng so sánh hiệu quả đơn mã `{sel_ticker}` qua 3 kỳ**")
    st.dataframe(single_sum_df.style.format({
        "Total Return [%]": "{:+.2f}", "Sharpe": "{:.3f}", "MaxDD [%]": "{:.2f}",
        "# Trades": "{:.0f}", "Win Rate [%]": "{:.1f}", "Exposure [%]": "{:.2f}",
    }, na_rep="—"), width="stretch", hide_index=True)

    # Tác dụng riêng của ADX: so với chính cặp tham số BB đó khi không lọc
    adx_parts = []
    for pname in ("Validation", "Testing"):
        m0 = run_single_on_period(df_tk, adx_base_p, *PERIODS[pname], cash_init, commission, strat="BB")["metrics"]
        m1 = single_runs[(pname, "BB + ADX")]["metrics"]
        adx_parts.append(
            f"**{pname}**: lợi nhuận {fmt_pct(m0['Total Return [%]'])} → {fmt_pct(m1['Total Return [%]'])}, "
            f"MaxDD {fmt_pct(m0['Max. Drawdown [%]'])} → {fmt_pct(m1['Max. Drawdown [%]'])}"
        )
    st.caption(
        f"🔎 Tác dụng riêng của bộ lọc ADX, so với BB({adx_base_p['bb_window']}, {adx_base_p['bb_std']:g}) không lọc: "
        + "; ".join(adx_parts) + "."
    )

    # Heatmap 234 tổ hợp + Bảng Top 10 Validation
    hm1, hm2 = st.columns([1.35, 1.0])
    with hm1:
        gdf = opt_res["grid_df"]
        pv = gdf.where(gdf["valid"]).pivot_table(index="bb_std", columns="bb_window", values="sharpe", aggfunc="mean")
        pv = pv.reindex(index=opt_res["s_grid"], columns=opt_res["w_grid"])
        fig_hm = go.Figure(data=go.Heatmap(
            z=pv.to_numpy(dtype=float),
            x=[str(w) for w in pv.columns],
            y=[f"{s:g}" for s in pv.index],
            colorscale="RdYlGn",
            zmid=0,
            hovertemplate="bb_window=%{x}<br>bb_std=%{y}<br>Sharpe=%{z:.3f}<extra></extra>",
            colorbar=dict(title="Sharpe"),
        ))
        fig_hm.add_trace(go.Scatter(
            x=[str(best_tr_p["bb_window"])], y=[f"{best_tr_p['bb_std']:g}"], mode="markers",
            name="Tốt nhất Train", marker=dict(symbol="star", size=16, color="blue", line=dict(width=1.5, color="white")),
        ))
        fig_hm.add_trace(go.Scatter(
            x=[str(final_p["bb_window"])], y=[f"{final_p['bb_std']:g}"], mode="markers",
            name="Chọn qua Valid", marker=dict(symbol="circle-open", size=16, color="black", line=dict(width=2.5)),
        ))
        fig_hm.update_layout(
            title=f"Heatmap Full Grid Search 234/234 tổ hợp – Training ({sel_ticker})",
            xaxis_title="bb_window (phiên)", yaxis_title="bb_std (k)",
            height=430, template="plotly_white",
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
            margin=dict(l=45, r=25, t=55, b=80),
        )
        show_fig(fig_hm, width="stretch")

    with hm2:
        st.markdown("**Top 10 ứng viên Training kiểm định trên Validation**")
        if not opt_res["valid_cands"].empty:
            st.dataframe(opt_res["valid_cands"].round(3), width="stretch", hide_index=True)
        else:
            st.caption("Không đủ ứng viên hợp lệ.")

    # Độ nhạy tham số 5x5 quanh điểm chọn (Hình 08 của notebook)
    with st.expander(f"🎯 Độ nhạy tham số 5×5 quanh BB({final_p['bb_window']}, {final_p['bb_std']:g}) – Training vs Validation", expanded=False):
        w0, k0 = final_p["bb_window"], final_p["bb_std"]
        sens_w = [w0 + i * 2 for i in range(-2, 3) if w0 + i * 2 >= 2]
        sens_k = [round(k0 + j * 0.25, 6) for j in range(-2, 3) if k0 + j * 0.25 > 0]
        s1, s2 = st.columns(2)
        for col_ui, pname in ((s1, "Training"), (s2, "Validation")):
            sdf = single_sensitivity(
                source_label, sel_ticker, use_adjusted_price, tuple((sw, sk) for sw in sens_w for sk in sens_k),
                PERIODS[pname], cash_init, commission, df_tk,
            )
            pv_s = sdf.pivot(index="bb_std", columns="bb_window", values="Sharpe")
            pos_rate = float((sdf["Return [%]"] > 0).mean() * 100.0)
            with col_ui:
                fig_s = go.Figure(data=go.Heatmap(
                    z=pv_s.to_numpy(dtype=float),
                    x=[str(c) for c in pv_s.columns],
                    y=[f"{r:g}" for r in pv_s.index],
                    text=np.round(pv_s.to_numpy(dtype=float), 2),
                    texttemplate="%{text}",
                    colorscale="RdYlGn",
                    zmid=0,
                ))
                fig_s.update_layout(
                    title=f"{pname}: Sharpe 5×5 (ô có lãi: {pos_rate:.0f}%)",
                    xaxis_title="bb_window", yaxis_title="bb_std",
                    height=320, template="plotly_white", margin=dict(l=35, r=20, t=45, b=35),
                )
                show_fig(fig_s, width="stretch")

    # Walk-Forward đơn mã (chạy khi bấm nút để trang mở nhanh)
    with st.expander(f"🔄 Walk-Forward Optimization (6 folds) cho {sel_ticker}", expanded=False):
        wf_key = f"single_wf_{sel_ticker}_{cash_init}_{commission:.5f}"
        if st.button(f"▶️ Chạy Walk-Forward đơn mã ({sel_ticker})", key=f"btn_{wf_key}"):
            wf_df, wf_eq, wf_bh = single_walk_forward(df_tk, cash_init, commission)
            st.session_state[wf_key] = (wf_df, wf_eq, wf_bh)
        if wf_key in st.session_state:
            wf_df, wf_eq, wf_bh = st.session_state[wf_key]
            show_fig(
                plot_equity_and_dd({"BB – Walk-Forward OOS": wf_eq, "Buy & Hold cùng kỳ": wf_bh}, cash_init, f"Walk-Forward đơn mã – {sel_ticker}"),
                width="stretch",
            )
            st.dataframe(wf_df.round(2), width="stretch", hide_index=True)
            n_unique_p = wf_df[["bb_window", "bb_std"]].dropna().drop_duplicates().shape[0]
            st.caption(f"Số bộ tham số khác nhau qua các fold: **{n_unique_p}/{len(wf_df)}** (càng nhiều → tham số càng nhạy với pha thị trường).")
        else:
            st.caption("Bấm nút phía trên để chạy Walk-Forward trượt cửa sổ (Train 250 / Test 126 phiên, quét lưới 234 tổ hợp mỗi fold).")

    with st.expander(f"📄 Danh sách giao dịch thực tế ({single_view_period} – {strat_on_chart})"):
        if not tr_df.empty:
            st.dataframe(tr_df.round(4), width="stretch", hide_index=True)
        else:
            st.info("Không phát sinh giao dịch trong kỳ đã chọn.")


# ------------------------------------------------------------
# TAB 4 (TIẾP): ĐỐI CHỨNG ĐA MÃ
# ------------------------------------------------------------
with tab_single:
    st.divider()
    st.markdown("### 🏆 Đối chứng chéo đa mã trên HOSE (Testing)")
    chosen_tickers = st.multiselect(
        "Chọn rổ cổ phiếu đối chứng:",
        options=stock_tickers,
        default=[t for t in BENCHMARK_TICKERS if t in stock_tickers],
    )
    if chosen_tickers:
        mt_df = run_multi_ticker_benchmark(
            source_key=source_label,
            tickers=tuple(chosen_tickers),
            use_adjusted_price=use_adjusted_price,
            train_period=PERIODS["Training"],
            valid_period=PERIODS["Validation"],
            test_period=PERIODS["Testing"],
            cash_init=cash_init,
            commission=commission,
            use_notebook_params=is_notebook_cfg,
            _panel=panel,
        )
        mb1, mb2 = st.columns(2)
        with mb1:
            fig_mr = go.Figure()
            fig_mr.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["BB tối ưu Return [%]"], name="BB tối ưu", marker_color="#10b981"))
            fig_mr.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["BB (20/2) Return [%]"], name="BB mặc định (20/2)", marker_color="#8b5cf6"))
            fig_mr.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["B&H Return [%]"], name="Buy & Hold", marker_color="#64748b"))
            fig_mr.update_layout(
                title="Testing: Total Return (%)", barmode="group", height=410, template="plotly_white",
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                margin=dict(l=45, r=20, t=55, b=75),
            )
            show_fig(fig_mr, width="stretch")
        with mb2:
            fig_md = go.Figure()
            fig_md.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["BB tối ưu MaxDD [%]"], name="BB tối ưu", marker_color="#10b981"))
            fig_md.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["BB (20/2) MaxDD [%]"], name="BB mặc định (20/2)", marker_color="#8b5cf6"))
            fig_md.add_trace(go.Bar(x=mt_df["Mã"], y=mt_df["B&H MaxDD [%]"], name="Buy & Hold", marker_color="#64748b"))
            fig_md.update_layout(
                title="Testing: Max Drawdown (%) (gần 0 càng tốt)", barmode="group", height=410, template="plotly_white",
                legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                margin=dict(l=45, r=20, t=55, b=75),
            )
            show_fig(fig_md, width="stretch")

        st.dataframe(mt_df.style.format({
            "BB tối ưu Return [%]": "{:+.2f}", "BB (20/2) Return [%]": "{:+.2f}", "B&H Return [%]": "{:+.2f}",
            "BB tối ưu MaxDD [%]": "{:.2f}", "BB (20/2) MaxDD [%]": "{:.2f}", "B&H MaxDD [%]": "{:.2f}",
            "BB tối ưu Sharpe": "{:.2f}",
        }), width="stretch", hide_index=True)

        n_m = len(mt_df)
        n_bh_win = int((mt_df["B&H Return [%]"] > mt_df["BB tối ưu Return [%]"]).sum())
        n_dd_win = int((mt_df["BB tối ưu MaxDD [%]"] > mt_df["B&H MaxDD [%]"]).sum())
        st.caption(
            f"📌 **Nhận xét:** Trong kỳ Testing, **Buy & Hold thắng lợi nhuận {n_bh_win}/{n_m} mã** "
            f"(TB B&H {mt_df['B&H Return [%]'].mean():+.2f}% vs BB tối ưu {mt_df['BB tối ưu Return [%]'].mean():+.2f}% "
            f"vs BB(20, 2) {mt_df['BB (20/2) Return [%]'].mean():+.2f}%), "
            f"nhưng **BB tối ưu giảm Max Drawdown ở {n_dd_win}/{n_m} mã**."
            + (" Tham số của ACB, FPT, VNM, HPG, SSI lấy từ notebook; mã khác do app quét lưới 234 tổ hợp." if is_notebook_cfg else "")
        )

        if bench_runs:
            st.markdown("**Giá tăng lúc nào, và chiến lược có đang giữ không? (Testing, %)**")
            move_df = pd.DataFrame([{"Mã": tk, **split_price_move(r)} for tk, r in bench_runs.items()])
            st.dataframe(move_df.style.format({c: "{:+.1f}" for c in move_df.columns if c != "Mã"}), width="stretch", hide_index=True)
            st.caption(
                "Cột \"Sau khi bán, chờ mua lại\" dương lớn nghĩa là bán sớm rồi giá chạy tiếp. "
                "Cột \"Trước lệnh mua đầu\" dương nghĩa là giá đã tăng trước khi có tín hiệu mua."
            )


# ------------------------------------------------------------
# TAB 5 (TIẾP): HẠN CHẾ & DỮ LIỆU
# ------------------------------------------------------------
with tab_check:
    st.divider()
    st.markdown("### ⚠️ Hạn chế của mô hình")
    st.markdown(
        """
        <div class="callout-warn">
            • Chưa mô phỏng lô 100 cổ phiếu, thời gian thanh toán T+2,5, biên độ trần sàn ±7% và thuế bán 0,1%.<br>
            • Dữ liệu chỉ gồm các mã có sẵn trong file, nên có thể thiếu mã đã hủy niêm yết (survivorship bias).<br>
            • Testing chỉ có một năm. Muốn kết luận chắc hơn cần thêm dữ liệu nhiều năm.<br>
            • Đối chứng RSI+MACD xếp hạng bằng MACD_hist chia cho giá, chưa chia cho độ biến động, nên có thể ưu tiên mã biến động mạnh.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### 🗄️ Kiểm toán & Khám phá bộ dữ liệu")
    audit_tbl = pd.DataFrame(
        [(k, str(v)) for k, v in audit_info.items() if k not in ("stock_tickers", "index_tickers", "extra_cols")],
        columns=["Hạng mục", "Giá trị"],
    )
    ac1, ac2 = st.columns([1.0, 1.4])
    with ac1:
        st.dataframe(audit_tbl, width="stretch", hide_index=True)
    with ac2:
        norm_vni = vnindex / vnindex.iloc[0] * 100.0
        fig_vni = go.Figure(go.Scatter(x=norm_vni.index, y=norm_vni.values, name="VNINDEX (gốc = 100)", line=dict(color="#0284c7", width=2)))
        for pn, (ps, pe) in PERIODS.items():
            clr = {"Training": "rgba(2,132,199,0.10)", "Validation": "rgba(245,158,11,0.12)", "Testing": "rgba(16,185,129,0.10)"}[pn]
            fig_vni.add_vrect(x0=ps, x1=pe, fillcolor=clr, line_width=0, annotation_text=pn, annotation_position="top left")
        fig_vni.update_layout(title="Chỉ số thị trường VNINDEX & 3 kỳ nghiên cứu (2020–2023)", height=360, template="plotly_white", yaxis_title="Gốc = 100")
        show_fig(fig_vni, width="stretch")

    with st.expander("📋 Xem mẫu dữ liệu sau làm sạch (100 dòng đầu của mã đang chọn)"):
        sample_tk = st.selectbox("Chọn mã xem dữ liệu:", stock_tickers, index=default_idx, key="data_sample_tk")
        st.dataframe(panel[sample_tk].head(100), width="stretch")
