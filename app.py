"""
AC420 Stock Report Card  |  app.py
Run locally:  streamlit run app.py
Needs the model/ folder exported from the Colab notebook.
"""

import json
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Report Card", page_icon="📊", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
SCORES = ["profitability", "earnings_quality", "financial_health", "valuation", "momentum_score"]
LABELS = {"profitability": "Profitability", "earnings_quality": "Earnings Quality",
          "financial_health": "Financial Health", "valuation": "Valuation",
          "momentum_score": "Momentum"}
GRADE_COLORS = {"A": "#1a9850", "B": "#91cf60", "C": "#fee08b", "D": "#fc8d59",
                "F": "#d73027", "N/A": "#bbbbbb"}
SEC_HEADERS = {"User-Agent": "BU AC420 student project contact@bu.edu"}

SIC2_NAMES = {
    1: "Agriculture", 10: "Metal Mining", 13: "Oil & Gas Extraction", 15: "Construction",
    20: "Food Products", 21: "Tobacco", 22: "Textiles", 23: "Apparel", 24: "Lumber & Wood",
    25: "Furniture", 26: "Paper", 27: "Printing & Publishing", 28: "Chemicals & Pharma",
    29: "Petroleum Refining", 30: "Rubber & Plastics", 32: "Stone, Clay, Glass",
    33: "Primary Metals", 34: "Fabricated Metals", 35: "Industrial Machinery & Computers",
    36: "Electronics & Semiconductors", 37: "Transportation Equipment",
    38: "Instruments & Medical Devices", 39: "Misc Manufacturing", 40: "Railroads",
    42: "Trucking", 44: "Water Transport", 45: "Airlines", 48: "Communications",
    49: "Utilities", 50: "Wholesale Durable", 51: "Wholesale Nondurable",
    53: "General Merchandise Stores", 54: "Food Stores", 56: "Apparel Stores",
    57: "Home Furniture Stores", 58: "Restaurants", 59: "Misc Retail",
    70: "Hotels", 72: "Personal Services", 73: "Software & Business Services",
    78: "Motion Pictures", 79: "Recreation", 80: "Health Services",
    82: "Education", 87: "Engineering & Management Services",
}


# --------------------------------------------------------------------------
# Load model outputs
# --------------------------------------------------------------------------
@st.cache_data
def load_model():
    with open(os.path.join(MODEL_DIR, "coefs.json")) as f:
        coefs = json.load(f)
    bench = pd.read_csv(os.path.join(MODEL_DIR, "benchmarks.csv"))
    bench["sic2"] = bench["sic2"].astype(str)
    bt = pd.read_csv(os.path.join(MODEL_DIR, "backtest.csv"))
    yp = os.path.join(MODEL_DIR, "backtest_yearly.csv")
    yearly = pd.read_csv(yp) if os.path.exists(yp) else None
    return coefs, bench, bt, yearly


try:
    COEFS, BENCH, BACKTEST, YEARLY = load_model()
except FileNotFoundError:
    st.error("Model files not found. Put the model/ folder from the Colab notebook next to app.py.")
    st.stop()

GRADE_CUTOFFS = [(float(c), g) for c, g in COEFS["grade_cutoffs"]]
OVERALL_CUTOFFS = COEFS["overall_cutoffs"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def letter(p):
    """Percentile (0 to 1) -> letter grade using the notebook's cutoffs."""
    if is_missing(p):
        return "N/A"
    for c, g in GRADE_CUTOFFS:
        if p >= c:
            return g
    return "F"


def overall_letter(prob):
    for _, g in GRADE_CUTOFFS:
        if prob >= OVERALL_CUTOFFS[g]:
            return g
    return "F"


def pick(df, names, col=0):
    """First available row from a yfinance statement (col 0 = most recent year)."""
    if df is None or df.empty:
        return np.nan
    for n in names:
        if n in df.index:
            try:
                v = df.loc[n].iloc[col]
                if pd.notna(v):
                    return float(v)
            except (IndexError, ValueError):
                pass
    return np.nan


def sdiv(a, b):
    try:
        if is_missing(a) or is_missing(b) or b == 0:
            return np.nan
        return a / b
    except TypeError:
        return np.nan


@st.cache_data(ttl=86400)
def sec_sic(ticker):
    """SIC code from SEC EDGAR (yfinance doesn't provide SIC)."""
    try:
        m = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers=SEC_HEADERS, timeout=10).json()
        cik = next((v["cik_str"] for v in m.values() if v["ticker"].upper() == ticker.upper()), None)
        if cik is None:
            return None
        sub = requests.get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json",
                           headers=SEC_HEADERS, timeout=10).json()
        sic = sub.get("sic")
        return int(sic) if sic else None
    except Exception:
        return None


@st.cache_data(ttl=3600)
def fetch(ticker):
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow
    hist = t.history(period="5y", auto_adjust=True)
    spy = yf.Ticker("SPY").history(period="5y", auto_adjust=True)
    return info, inc, bal, cf, hist, spy


def twelve_month_return(h):
    if h is None or len(h) < 200:
        return np.nan
    c = h["Close"].dropna()
    past = c[c.index <= c.index[-1] - pd.Timedelta(days=365)]
    return np.nan if past.empty else c.iloc[-1] / past.iloc[-1] - 1


def compute_metrics(info, inc, bal, cf, hist, spy, col=0):
    ni = pick(inc, ["Net Income", "Net Income Common Stockholders"], col)
    sale = pick(inc, ["Total Revenue", "Operating Revenue"], col)
    ebit = pick(inc, ["EBIT", "Operating Income"], col)
    at = pick(bal, ["Total Assets"], col)
    lt = pick(bal, ["Total Liabilities Net Minority Interest", "Total Liabilities"], col)
    ceq = pick(bal, ["Stockholders Equity", "Common Stock Equity"], col)
    act = pick(bal, ["Current Assets"], col)
    lct = pick(bal, ["Current Liabilities"], col)
    re = pick(bal, ["Retained Earnings"], col)
    ocf = pick(cf, ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"], col)

    mv = info.get("marketCap", np.nan) if col == 0 else np.nan
    if is_missing(mv) and not hist.empty and info.get("sharesOutstanding"):
        mv = hist["Close"].iloc[-1] * info["sharesOutstanding"]

    pos_eq = ceq if (not is_missing(ceq) and ceq > 0) else np.nan
    m = {
        "roa": sdiv(ni, at),
        "roe": sdiv(ni, pos_eq),
        "profit_margin": sdiv(ni, sale),
        "asset_turnover": sdiv(sale, at),
        "equity_multiplier": sdiv(at, pos_eq),
        "accruals": sdiv(ni - ocf, at) if not (is_missing(ni) or is_missing(ocf)) else np.nan,
        "earnings_yield": sdiv(ni, mv),
        "book_to_market": sdiv(ceq, mv),
        "momentum": (twelve_month_return(hist) - twelve_month_return(spy)) if col == 0 else np.nan,
    }
    parts = [sdiv(act - lct, at) if not (is_missing(act) or is_missing(lct)) else np.nan,
             sdiv(re, at), sdiv(ebit, at), sdiv(mv, lt), sdiv(sale, at)]
    w = [1.2, 1.4, 3.3, 0.6, 1.0]
    m["z_score"] = np.nan if any(is_missing(p) for p in parts) else sum(a * b for a, b in zip(w, parts))
    m["_raw"] = dict(net_income=ni, revenue=sale, total_assets=at, common_equity=ceq,
                     operating_cash_flow=ocf, market_value=mv)
    return m


def bench_row(metric, sic2):
    rows = BENCH[(BENCH["sic2"] == str(sic2)) & (BENCH["metric"] == metric)]
    if rows.empty:
        rows = BENCH[(BENCH["sic2"] == "ALL") & (BENCH["metric"] == metric)]
    return None if rows.empty else rows.iloc[0]


def percentile(value, metric, sic2):
    r = bench_row(metric, sic2)
    if is_missing(value) or r is None:
        return np.nan
    qs = np.linspace(0, 1, 21)
    vals = np.array([r[f"p{int(q*100)}"] for q in qs])
    vals, idx = np.unique(vals, return_index=True)
    return float(np.interp(value, vals, qs[idx]))


def bench_median(metric, sic2):
    r = bench_row(metric, sic2)
    return np.nan if r is None else float(r["p50"])


def scores_from_metrics(m, sic2):
    p = {k: percentile(m[k], k, sic2) for k in
         ["roa", "accruals", "z_score", "earnings_yield", "book_to_market", "momentum"]}
    val = [x for x in (p["earnings_yield"], p["book_to_market"]) if not is_missing(x)]
    return {
        "profitability": p["roa"],
        "earnings_quality": np.nan if is_missing(p["accruals"]) else 1 - p["accruals"],
        "financial_health": p["z_score"],
        "valuation": np.mean(val) if val else np.nan,
        "momentum_score": p["momentum"],
    }


def logit_prob(s):
    b = COEFS["logit"]
    z = b["const"] + sum(b[k] * (0.5 if is_missing(s[k]) else s[k]) for k in SCORES)
    return 1 / (1 + math.exp(-z))


def grade_tile(col, title, grade, sub):
    col.markdown(
        f"""<div style="border-radius:12px;padding:14px;text-align:center;
        background:{GRADE_COLORS[grade]};color:#111">
        <div style="font-size:14px;font-weight:600">{title}</div>
        <div style="font-size:44px;font-weight:800;line-height:1.1">{grade}</div>
        <div style="font-size:12px">{sub}</div></div>""",
        unsafe_allow_html=True)


def nz(v):
    return None if is_missing(v) else v


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("📊 Stock Report Card")
ticker = st.sidebar.text_input("Ticker", "AAPL").strip().upper()
st.sidebar.markdown("**Custom weights** (your own blend, separate from the model grade)")
weights = {k: st.sidebar.slider(LABELS[k], 0.0, 1.0, 0.2, 0.05) for k in SCORES}
stt = COEFS["stats"]
st.sidebar.caption(
    f"Model trained on Compustat {stt['train_years'][0]} to {stt['train_years'][1]}, "
    f"tested {stt['test_years'][0]} to {stt['test_years'][1]}. "
    f"Benchmarks use fiscal years {COEFS['benchmark_years'][0]} to {COEFS['benchmark_years'][1]}. "
    "Not investment advice.")

tab_card, tab_bt, tab_method = st.tabs(["Report Card", "Backtest", "Method & Model"])

# --------------------------------------------------------------------------
# Report card
# --------------------------------------------------------------------------
with tab_card:
    if not ticker:
        st.info("Enter a ticker in the sidebar.")
        st.stop()

    with st.spinner(f"Pulling {ticker} from Yahoo Finance..."):
        try:
            info, inc, bal, cf, hist, spy = fetch(ticker)
        except Exception as e:
            st.error(f"Couldn't load {ticker}: {e}")
            st.stop()

    if inc is None or inc.empty or bal is None or bal.empty:
        st.error(f"No financial statements found for {ticker}. Try another ticker.")
        st.stop()

    sic = sec_sic(ticker)
    detected = sic // 100 if sic else None
    options = sorted(int(s) for s in BENCH["sic2"].unique() if s != "ALL")
    fmt = lambda s: f"{s:02d} · {SIC2_NAMES.get(s, 'SIC ' + str(s))}"
    idx = options.index(detected) if detected in options else 0
    sic2 = st.sidebar.selectbox("Industry (2 digit SIC)", options, index=idx, format_func=fmt)
    if detected is None:
        st.sidebar.warning("Couldn't detect the industry from SEC. Pick one above.")
    elif detected not in options:
        st.sidebar.warning(f"SIC {sic} has no benchmark. Pick the closest industry.")
    if sic and 6000 <= sic <= 6999:
        st.warning("This is a bank or financial firm. The model excludes financials, so these grades are unreliable.")

    m = compute_metrics(info, inc, bal, cf, hist, spy)
    s = scores_from_metrics(m, sic2)
    prob = logit_prob(s)
    overall = overall_letter(prob)

    st.title(f"{info.get('longName', ticker)} ({ticker})")
    fy = inc.columns[0]
    st.caption(f"Industry peers: {fmt(sic2)}  ·  Latest fiscal year: {fy.date() if hasattr(fy, 'date') else fy}")

    c0, *cats = st.columns([1.4, 1, 1, 1, 1, 1])
    grade_tile(c0, "OVERALL (model)", overall, f"Chance of beating market next yr: {prob:.0%}")
    for col, k in zip(cats, SCORES):
        grade_tile(col, LABELS[k], letter(s[k]), "n/a" if is_missing(s[k]) else f"{s[k]:.0%} percentile")

    wsum = sum(weights.values())
    custom = sum(weights[k] * (0.5 if is_missing(s[k]) else s[k]) for k in SCORES) / wsum if wsum else np.nan
    st.markdown(f"**Your custom weighted grade:** {letter(custom)} "
                f"({'n/a' if is_missing(custom) else f'{custom:.0%}'} weighted percentile)")

    left, right = st.columns(2)
    with left:
        theta = [LABELS[k] for k in SCORES] + [LABELS[SCORES[0]]]
        vals = [0 if is_missing(s[k]) else s[k] * 100 for k in SCORES]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * 6, theta=theta, name="Industry median",
                                      line=dict(dash="dash", color="gray")))
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta, fill="toself", name=ticker))
        fig.update_layout(title="Scores vs industry (percentile)", polar=dict(radialaxis=dict(range=[0, 100])),
                          height=420, margin=dict(t=60, b=20))
        st.plotly_chart(fig, width="stretch")
    with right:
        z = m["z_score"]
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=nz(z), title={"text": "Altman Z score"},
            gauge={"axis": {"range": [0, 6]}, "bar": {"color": "black"},
                   "steps": [{"range": [0, 1.81], "color": "#d73027"},
                             {"range": [1.81, 2.99], "color": "#fee08b"},
                             {"range": [2.99, 6], "color": "#1a9850"}]}))
        fig.update_layout(height=420, margin=dict(t=60, b=20))
        st.plotly_chart(fig, width="stretch")
        zone = "n/a" if is_missing(z) else "Safe" if z > 2.99 else "Grey" if z > 1.81 else "Distress"
        st.caption(f"Zone: **{zone}**  (Distress below 1.81, Grey 1.81 to 2.99, Safe above 2.99)")

    st.subheader("Key ratios vs industry median")
    ratio_list = [("roa", "ROA"), ("roe", "ROE"), ("profit_margin", "Net margin"),
                  ("asset_turnover", "Asset turnover"), ("equity_multiplier", "Equity multiplier"),
                  ("accruals", "Accruals / assets"), ("earnings_yield", "Earnings yield (1/PE)"),
                  ("book_to_market", "Book to market")]
    cols = st.columns(4)
    for i, (k, lab) in enumerate(ratio_list):
        f = go.Figure(go.Bar(x=[ticker, "Industry median"], y=[nz(m[k]), bench_median(k, sic2)],
                             marker_color=["#2c7fb8", "#bbbbbb"]))
        f.update_layout(title=lab, height=260, margin=dict(t=40, b=10, l=10, r=10))
        cols[i % 4].plotly_chart(f, width="stretch")

    st.subheader("Trends")
    t1, t2 = st.columns(2)
    with t1:
        yrs, roas, margins = [], [], []
        for c in range(min(4, inc.shape[1])):
            mm = compute_metrics(info, inc, bal, cf, hist, spy, col=c)
            yrs.append(str(getattr(inc.columns[c], "year", inc.columns[c])))
            roas.append(nz(mm["roa"]))
            margins.append(nz(mm["profit_margin"]))
        f = go.Figure()
        f.add_trace(go.Scatter(x=yrs[::-1], y=roas[::-1], mode="lines+markers", name="ROA"))
        f.add_trace(go.Scatter(x=yrs[::-1], y=margins[::-1], mode="lines+markers", name="Net margin"))
        f.update_layout(title="Profitability trend", yaxis_tickformat=".0%", height=350)
        st.plotly_chart(f, width="stretch")
    with t2:
        if not hist.empty:
            f = go.Figure(go.Scatter(x=hist.index, y=hist["Close"] / hist["Close"].iloc[0] * 100, name=ticker))
            if not spy.empty:
                f.add_trace(go.Scatter(x=spy.index, y=spy["Close"] / spy["Close"].iloc[0] * 100,
                                       name="SPY", line=dict(dash="dot")))
            f.update_layout(title="Price, 5 years (start = 100)", height=350)
            st.plotly_chart(f, width="stretch")

    with st.expander("Raw inputs from Yahoo Finance"):
        st.json({k: nz(v) for k, v in m["_raw"].items()})
        st.json({k: (None if is_missing(v) else round(v, 4)) for k, v in m.items() if k != "_raw"})

# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
with tab_bt:
    st.header("Did the grades work? (out of sample)")
    st.caption(f"Model trained only on data through {stt['train_years'][1]}, then tested on "
               f"fiscal years {stt['test_years'][0]} to {stt['test_years'][1]}.")
    bt = BACKTEST.dropna(subset=["avg_excess_return"])
    f = go.Figure(go.Bar(x=bt["overall_grade"], y=bt["pct_beat_market"],
                         marker_color=[GRADE_COLORS[g] for g in bt["overall_grade"]],
                         text=[f"{v:.0%}" for v in bt["pct_beat_market"]], textposition="outside"))
    f.update_layout(title="Share of stocks that beat the market next year, by overall grade",
                    yaxis_tickformat=".0%", height=420)
    st.plotly_chart(f, width="stretch")
    f = go.Figure(go.Bar(x=bt["overall_grade"], y=bt["avg_excess_return"],
                         marker_color=[GRADE_COLORS[g] for g in bt["overall_grade"]],
                         text=[f"{v:.1%}" for v in bt["avg_excess_return"]], textposition="outside"))
    f.update_layout(title="Average next year return vs market, by overall grade",
                    yaxis_tickformat=".0%", height=420)
    st.plotly_chart(f, width="stretch")
    if YEARLY is not None and "A_minus_F" in YEARLY:
        f = go.Figure(go.Bar(x=YEARLY["fiscal_year"], y=YEARLY["A_minus_F"],
                             marker_color=["#1a9850" if v > 0 else "#d73027" for v in YEARLY["A_minus_F"].fillna(0)]))
        f.update_layout(title="A minus F return spread by year", yaxis_tickformat=".0%", height=350)
        st.plotly_chart(f, width="stretch")
    st.dataframe(bt, width="stretch")

# --------------------------------------------------------------------------
# Method
# --------------------------------------------------------------------------
with tab_method:
    st.header("How the grades are built")
    st.markdown("""
| Category | Metric |
|---|---|
| Profitability | ROA, with DuPont breakdown (margin × turnover × leverage) |
| Earnings quality | Accruals = (Net income − Operating cash flow) / Assets, lower is better |
| Financial health | Altman Z score |
| Valuation | Earnings yield (1/PE) and book to market |
| Momentum | Past 12 month return minus the market |

Each metric is ranked against same industry, same year peers (GICS industry in training).
Percentile → grade: **A** top 15%, **B** next 20%, **C** middle 30%, **D** next 20%, **F** bottom 15%.

**Overall grade** = the logit model's probability of beating the market next year, graded with the same bands.
""")
    st.subheader("Model coefficients")
    coef_df = pd.DataFrame({"Logit coef": COEFS["logit"], "Logit p value": COEFS["logit_pvalues"],
                            "OLS coef": COEFS["ols"], "OLS p value": COEFS["ols_pvalues"]}).rename(index=LABELS)
    st.dataframe(coef_df.style.format("{:.4f}"), width="stretch")
    a, b, c = st.columns(3)
    a.metric("OLS R² (test)", f"{stt['ols_r2_test']:.3f}")
    b.metric("Logit AUC (test)", f"{stt['logit_auc_test']:.3f}")
    c.metric("Test stocks that beat market", f"{stt['test_beat_rate']:.1%}")
    st.info("Low R² is expected. Markets are largely efficient, so public accounting data explains only a "
            "small part of next year returns. What matters is whether the grade ranks stocks in the right "
            "order, which the Backtest tab shows.")
