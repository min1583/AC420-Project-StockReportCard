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
import plotly.io as pio
import requests
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Report Card by Edward Cho and Hyunmin Cho", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------
INK = "#191919"
INK_2 = "#666666"
GRID = "#ececec"
THEME = "#1f8a5b"          # app accent color (green)
THEME_2 = "#8cc9a8"        # lighter green for a second series
THEME_FILL = "rgba(31,138,91,0.14)"
GRAY = "#b5b5b5"
RED = "#d64545"
GRADE_COLORS = {"A": "#1f8a5b", "B": "#7cc59b", "C": "#a3a3a3", "D": "#ee8f8f",
                "F": "#d64545", "N/A": "#d0d0d0"}

pio.templates["clean"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", size=13, color=INK),
    paper_bgcolor="white", plot_bgcolor="white",
    margin=dict(l=8, r=8, t=36, b=8),
    title=dict(font=dict(size=14, color=INK), x=0, xanchor="left"),
    xaxis=dict(showgrid=False, linecolor=GRID, ticks="", tickfont=dict(color=INK_2)),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_2)),
    legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right",
                font=dict(size=12, color=INK_2)),
    hoverlabel=dict(bgcolor="white", font_size=12),
    bargap=0.35,
))
pio.templates.default = "clean"

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
h1, h2, h3 {letter-spacing: -0.01em;}
.muted {color: #666; font-size: 0.85rem;}
.card {border: 1px solid #ececec; border-radius: 12px; padding: 18px 20px; background: #fff;}
.section-title {font-size: 1.05rem; font-weight: 600; margin: 1.6rem 0 0.6rem 0;}
.badge {display:inline-flex; align-items:center; justify-content:center; border-radius: 8px;
        color:#fff; font-weight:700;}
.cat-row {display:grid; grid-template-columns: 150px 34px 1fr 52px; align-items:center;
          gap: 12px; padding: 9px 0; border-bottom: 1px solid #f2f2f2;}
.cat-row:last-child {border-bottom: none;}
.bar-track {position:relative; height:6px; background:#efefef; border-radius:3px;}
.bar-fill {position:absolute; left:0; top:0; height:6px; border-radius:3px;}
.bar-mid {position:absolute; left:50%; top:-4px; width:1px; height:14px; background:#999;}
table.ratios {width:100%; border-collapse:collapse; font-size:0.9rem; border:none !important;}
table.ratios th, table.ratios td {border-left:none !important; border-right:none !important; border-top:none !important;}
table.ratios th {text-align:left; color:#666; font-weight:500; padding:8px 6px; border-bottom:1px solid #e6e6e6;}
table.ratios td {padding:9px 6px; border-bottom:1px solid #f2f2f2;}
table.ratios td.num {text-align:right; font-variant-numeric: tabular-nums;}
.stat-label {color:#666; font-size:0.8rem;}
.note {margin-bottom:14px; background:#eef6f1; border-left:3px solid #1f8a5b; border-radius:8px; padding:12px 16px; color:#1d4d36; font-size:0.92rem;}
.section-title {border-left:3px solid #1f8a5b; padding-left:10px;}
.stat-value {color:#191919;}
.card.kpi {border-top:3px solid #1f8a5b;}
.stat-value {font-size:1.6rem; font-weight:650; line-height:1.2;}
/* green theme for Streamlit widgets (no config file needed) */
[data-testid="stTab"][aria-selected="true"], [data-testid="stTab"][aria-selected="true"] * {color:#1f8a5b !important; border-bottom-color:#1f8a5b !important;}
[data-testid="stTab"][aria-selected="true"] > div:not([data-testid]) {background-color:#1f8a5b !important;}
[data-testid="stSlider"] [role="group"] > div > div {filter: hue-rotate(165deg) saturate(0.75) brightness(0.85);}
section[data-testid="stSidebar"] {background-color:#f3f7f4;}
</style>
""", unsafe_allow_html=True)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
SCORES = ["profitability", "earnings_quality", "financial_health", "valuation", "momentum_score"]
LABELS = {"profitability": "Profitability", "earnings_quality": "Earnings Quality",
          "financial_health": "Financial Health", "valuation": "Valuation",
          "momentum_score": "Momentum"}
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
    # accept either column naming from the notebook
    bt = bt.rename(columns={"avg_momentum": "avg_excess_return",
                            "median_momentum": "median_excess_return"})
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
STATS = COEFS["stats"]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def letter(p):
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


def nz(v):
    return None if is_missing(v) else v


@st.cache_data(ttl=86400)
def sec_sic(ticker):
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
    # Yahoo's info endpoint sometimes comes back empty, so try fast_info for market cap
    if not info.get("marketCap"):
        try:
            mc = t.fast_info["market_cap"]
            if mc:
                info["marketCap"] = float(mc)
        except Exception:
            pass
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
    if col == 0 and is_missing(mv) and not hist.empty:
        # last resort: shares from the balance sheet times the latest close
        shares = info.get("sharesOutstanding") or pick(bal, ["Ordinary Shares Number", "Share Issued"], 0)
        if not is_missing(shares):
            mv = float(hist["Close"].iloc[-1]) * shares

    # Average of this year and last year, same as the notebook (falls back to this year if no prior year)
    at_prev = pick(bal, ["Total Assets"], col + 1)
    ceq_prev = pick(bal, ["Stockholders Equity", "Common Stock Equity"], col + 1)
    avg_at = at if is_missing(at_prev) else (at + at_prev) / 2
    avg_eq = ceq if is_missing(ceq_prev) else (ceq + ceq_prev) / 2
    pos_eq = avg_eq if (not is_missing(avg_eq) and avg_eq > 0) else np.nan
    m = {
        "roa": sdiv(ni, avg_at),
        "roe": sdiv(ni, pos_eq),
        "profit_margin": sdiv(ni, sale),
        "asset_turnover": sdiv(sale, avg_at),
        "equity_multiplier": sdiv(avg_at, pos_eq),
        "accruals": sdiv(ni - ocf, avg_at) if not (is_missing(ni) or is_missing(ocf)) else np.nan,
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


def fmt_val(v, kind):
    if is_missing(v):
        return "n/a"
    if kind == "pct":
        return f"{v:.1%}"
    return f"{v:.2f}"


def badge(g, size=30, font=15):
    return (f'<span class="badge" style="width:{size}px;height:{size}px;font-size:{font}px;'
            f'background:{GRADE_COLORS[g]}">{g}</span>')


def pct_bar(p, g):
    w = 0 if is_missing(p) else max(2, p * 100)
    return (f'<div class="bar-track"><div class="bar-fill" style="width:{w}%;background:{GRADE_COLORS[g]}"></div>'
            f'<div class="bar-mid" title="Industry median"></div></div>')


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.markdown("### 📊 Stock Report Card")
ticker = st.sidebar.text_input("Ticker", "AAPL").strip().upper()
industry_slot = st.sidebar.empty()
with st.sidebar.expander("Custom weights"):
    st.caption("Build your own blend. This is separate from the model grade.")
    weights = {k: st.slider(LABELS[k], 0.0, 1.0, 0.2, 0.05) for k in SCORES}
st.sidebar.caption(
    f"Model trained on Compustat {STATS['train_years'][0]} to {STATS['train_years'][1]}, "
    f"tested {STATS['test_years'][0]} to {STATS['test_years'][1]}. Industry benchmarks use "
    f"fiscal years {COEFS['benchmark_years'][0]} to {COEFS['benchmark_years'][1]}. Not investment advice.")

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
    with industry_slot.container():
        sic2 = st.selectbox("Industry peers (2 digit SIC)", options, index=idx, format_func=fmt)
        if detected is None:
            st.warning("Couldn't detect the industry from SEC. Pick one above.")
        elif detected not in options:
            st.warning(f"SIC {sic} has no benchmark. Pick the closest industry.")
    if sic and 6000 <= sic <= 6999:
        st.warning("This is a bank or financial firm. The model excludes financials, so these grades are unreliable.")
    fin_ccy = info.get("financialCurrency")
    if fin_ccy and fin_ccy != "USD":
        st.warning(f"Financial statements are in {fin_ccy}, not USD. The model was trained on USD filers only.")
    if is_missing(pick(inc, ["Total Revenue", "Operating Revenue"])) or pick(inc, ["Total Revenue", "Operating Revenue"]) <= 0:
        st.warning("This company reports no revenue. The model was trained only on firms with revenue, so grades are unreliable.")

    m = compute_metrics(info, inc, bal, cf, hist, spy)
    s = scores_from_metrics(m, sic2)
    missing_cats = [LABELS[k] for k in SCORES if is_missing(s[k])]
    if missing_cats:
        st.warning(f"Yahoo Finance didn't return enough data for: {', '.join(missing_cats)}. "
                   "Those count as average in the overall grade, so treat it with caution.")
    prob = logit_prob(s)
    overall = overall_letter(prob)
    fy = inc.columns[0]
    fy_txt = fy.date() if hasattr(fy, "date") else fy

    # ---- header
    st.markdown(f"## {info.get('longName', ticker)} <span class='muted'>({ticker})</span>",
                unsafe_allow_html=True)
    st.markdown(f"<div class='muted'>Peers: {fmt(sic2)} &nbsp;·&nbsp; Latest fiscal year {fy_txt}</div>",
                unsafe_allow_html=True)
    st.write("")

    # ---- hero: overall grade + category rows
    left, right = st.columns([1, 2], gap="large")
    with left:
        base = STATS["test_beat_rate"]
        st.markdown(f"""
        <div class="card" style="text-align:center;min-height:306px">
          <div class="stat-label">OVERALL GRADE</div>
          <div style="margin:14px 0 10px 0">{badge(overall, 84, 46)}</div>
          <div style="font-size:1.9rem;font-weight:650">{prob:.0%}</div>
          <div class="muted">chance of beating the market next year</div>
          <div class="muted" style="margin-top:10px">Average stock in test period: {base:.0%}</div>
        </div>""", unsafe_allow_html=True)
    with right:
        rows = ""
        for k in SCORES:
            g = letter(s[k])
            ptxt = "n/a" if is_missing(s[k]) else f"{s[k]*100:.0f}th"
            rows += (f'<div class="cat-row"><div>{LABELS[k]}</div><div>{badge(g)}</div>'
                     f'<div>{pct_bar(s[k], g)}</div><div class="muted" style="text-align:right">{ptxt}</div></div>')
        st.markdown(f"""<div class="card"><div class="stat-label" style="margin-bottom:4px">
            CATEGORY GRADES &nbsp;<span style="font-weight:400">(percentile vs industry peers, line = median)</span>
            </div>{rows}</div>""", unsafe_allow_html=True)

    wsum = sum(weights.values())
    custom = sum(weights[k] * (0.5 if is_missing(s[k]) else s[k]) for k in SCORES) / wsum if wsum else np.nan
    st.markdown(f"<div class='muted' style='margin-top:8px'>Custom weighted grade "
                f"(sidebar): <b>{letter(custom)}</b> "
                f"({'n/a' if is_missing(custom) else f'{custom*100:.0f}th percentile'})</div>",
                unsafe_allow_html=True)

    # ---- profile radar + health and DuPont
    st.markdown("<div class='section-title'>Profile</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        theta = [LABELS[k] for k in SCORES] + [LABELS[SCORES[0]]]
        vals = [0 if is_missing(s[k]) else s[k] * 100 for k in SCORES]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[50] * 6, theta=theta, name="Industry median",
                                      line=dict(dash="dot", color=GRAY, width=1.5),
                                      hoverinfo="skip"))
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta, fill="toself", name=ticker,
                                      line=dict(color=THEME, width=2), fillcolor=THEME_FILL,
                                      hovertemplate="%{theta}: %{r:.0f}th percentile<extra></extra>"))
        fig.update_layout(height=330, margin=dict(l=40, r=40, t=30, b=20),
                          polar=dict(bgcolor="white",
                                     radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75], gridcolor=GRID,
                                                     tickfont=dict(size=10, color=INK_2), linecolor=GRID),
                                     angularaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(size=12))),
                          legend=dict(y=-0.08, yanchor="top", x=0.5, xanchor="center"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with c2:
        z = m["z_score"]
        if is_missing(z):
            zone, pos = "n/a", 0
        else:
            zone = "Safe" if z > 2.99 else "Grey" if z > 1.81 else "Distress"
            pos = min(max(z, 0), 6) / 6 * 100
        zcolor = {"Safe": THEME, "Grey": "#a3a3a3", "Distress": RED}.get(zone, INK_2)
        st.markdown(f"""
        <div class="card">
          <div class="stat-label">ALTMAN Z SCORE</div>
          <div style="display:flex;align-items:baseline;gap:10px;margin:4px 0 12px 0">
            <span class="stat-value">{'n/a' if is_missing(z) else f'{z:.2f}'}</span>
            <span style="color:{zcolor};font-weight:600">{zone} zone</span></div>
          <div style="position:relative;height:10px;display:flex;border-radius:5px;overflow:hidden">
            <div style="width:30.2%;background:#f4caca"></div>
            <div style="width:19.7%;background:#e6e6e6"></div>
            <div style="width:50.1%;background:#c7e5d4"></div>
          </div>
          <div style="position:relative;height:0">
            <div style="position:absolute;left:calc({pos}% - 1px);top:-14px;width:3px;height:18px;
                 background:{INK};border-radius:2px"></div></div>
          <div style="position:relative;height:18px;margin-top:4px" class="muted">
            <span style="position:absolute;left:0">0</span>
            <span style="position:absolute;left:30.2%;transform:translateX(-50%)">1.81</span>
            <span style="position:absolute;left:49.9%;transform:translateX(-50%)">2.99</span>
            <span style="position:absolute;right:0">6+</span></div>
        </div>""", unsafe_allow_html=True)

        st.write("")
        dup = [("Profit margin", "profit_margin", "pct"), ("Asset turnover", "asset_turnover", "x"),
               ("Equity multiplier", "equity_multiplier", "x")]
        cells = ""
        for i, (lab, k, kind) in enumerate(dup):
            v = fmt_val(m[k], kind) + ("" if kind == "pct" or is_missing(m[k]) else "×")
            med = bench_median(k, sic2)
            medt = fmt_val(med, kind) + ("" if kind == "pct" or is_missing(med) else "×")
            op = "<div style='align-self:center;color:#999;font-size:1.2rem'>×</div>" if i < 2 else ""
            cells += (f"<div style='flex:1'><div class='stat-label'>{lab}</div>"
                      f"<div style='font-size:1.25rem;font-weight:650'>{v}</div>"
                      f"<div class='muted'>median {medt}</div></div>{op}")
        roe_txt = fmt_val(m["roe"], "pct")
        st.markdown(f"""
        <div class="card">
          <div class="stat-label">DUPONT &nbsp;<span style="font-weight:400">ROE = margin × turnover × leverage</span></div>
          <div style="display:flex;align-items:baseline;gap:10px;margin:4px 0 12px 0">
            <span class="stat-value">{roe_txt}</span><span class="muted">ROE &nbsp;·&nbsp; industry median {fmt_val(bench_median('roe', sic2), 'pct')}</span></div>
          <div style="display:flex;gap:10px">{cells}</div>
        </div>""", unsafe_allow_html=True)

    # ---- ratio table
    st.markdown("<div class='section-title'>Key ratios vs industry</div>", unsafe_allow_html=True)
    ratio_list = [("ROA", "roa", "pct", True), ("ROE", "roe", "pct", True),
                  ("Net margin", "profit_margin", "pct", True), ("Asset turnover", "asset_turnover", "x", True),
                  ("Accruals / assets", "accruals", "pct", False),
                  ("Earnings yield (1/PE)", "earnings_yield", "pct", True),
                  ("Book to market", "book_to_market", "x", True),
                  ("12 month return vs market", "momentum", "pct", True)]
    trs = ""
    for lab, k, kind, higher_better in ratio_list:
        p = percentile(m[k], k, sic2)
        if not is_missing(p) and not higher_better:
            p = 1 - p
        g = letter(p)
        ptxt = "n/a" if is_missing(p) else f"{p*100:.0f}th"
        trs += (f"<tr><td>{lab}</td><td class='num'>{fmt_val(m[k], kind)}</td>"
                f"<td class='num' style='color:#666'>{fmt_val(bench_median(k, sic2), kind)}</td>"
                f"<td style='width:34%;padding-left:18px'>{pct_bar(p, g)}</td>"
                f"<td class='num' style='color:#666;width:60px'>{ptxt}</td></tr>")
    st.markdown(f"""<div class="card" style="padding:8px 16px"><table class="ratios">
        <tr><th>Ratio</th><th style="text-align:right">{ticker}</th><th style="text-align:right">Industry median</th>
        <th style="padding-left:18px">Percentile (higher = better)</th><th></th></tr>{trs}</table></div>""",
                unsafe_allow_html=True)

    # ---- trends
    st.markdown("<div class='section-title'>Trends</div>", unsafe_allow_html=True)
    t1, t2 = st.columns(2, gap="large")
    with t1:
        yrs, roas, margins = [], [], []
        for c in range(min(4, inc.shape[1])):
            mm = compute_metrics(info, inc, bal, cf, hist, spy, col=c)
            yrs.append(str(getattr(inc.columns[c], "year", inc.columns[c])))
            roas.append(nz(mm["roa"]))
            margins.append(nz(mm["profit_margin"]))
        f = go.Figure()
        f.add_trace(go.Scatter(x=yrs[::-1], y=roas[::-1], mode="lines+markers", name="ROA",
                               line=dict(color=THEME, width=2), marker=dict(size=8)))
        f.add_trace(go.Scatter(x=yrs[::-1], y=margins[::-1], mode="lines+markers", name="Net margin",
                               line=dict(color=THEME_2, width=2), marker=dict(size=8)))
        f.update_layout(title="Profitability", yaxis_tickformat=".0%", height=290,
                        xaxis_type="category", hovermode="x unified")
        st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    with t2:
        if not hist.empty:
            f = go.Figure()
            f.add_trace(go.Scatter(x=hist.index, y=hist["Close"] / hist["Close"].iloc[0] * 100, name=ticker,
                                   line=dict(color=THEME, width=2)))
            if not spy.empty:
                f.add_trace(go.Scatter(x=spy.index, y=spy["Close"] / spy["Close"].iloc[0] * 100,
                                       name="S&P 500 (SPY)", line=dict(color=GRAY, width=1.5)))
            f.update_layout(title="Price, last 5 years (start = 100)", height=290, hovermode="x unified")
            st.plotly_chart(f, width="stretch", config={"displayModeBar": False})

    with st.expander("Raw inputs from Yahoo Finance"):
        st.json({k: nz(v) for k, v in m["_raw"].items()})

# --------------------------------------------------------------------------
# Backtest
# --------------------------------------------------------------------------
with tab_bt:
    bt = BACKTEST.dropna(subset=["avg_excess_return"]).copy()
    st.markdown("## Did the grades work?")
    st.markdown(f"<div class='muted'>Out of sample. The model was trained only on data through "
                f"{STATS['train_years'][1]}, then every stock was graded and tracked over fiscal years "
                f"{STATS['test_years'][0]} to {STATS['test_years'][1]}.</div>", unsafe_allow_html=True)
    st.write("")

    a_row = bt[bt["overall_grade"] == "A"].iloc[0]
    f_row = bt[bt["overall_grade"] == "F"].iloc[0]
    wins = total = None
    if YEARLY is not None and "A_minus_F" in YEARLY:
        wins, total = int((YEARLY["A_minus_F"] > 0).sum()), int(YEARLY["A_minus_F"].notna().sum())
    k1, k2, k3, k4 = st.columns(4)
    for col, lab, val in [
        (k1, "A stocks that beat the market", f"{a_row['pct_beat_market']:.0%}"),
        (k2, "F stocks that beat the market", f"{f_row['pct_beat_market']:.0%}"),
        (k3, "Years A beat F", f"{wins} of {total}" if wins is not None else "n/a"),
        (k4, "Logit AUC (0.5 = coin flip)", f"{STATS['logit_auc_test']:.2f}")]:
        col.markdown(f"<div class='card kpi'><div class='stat-label'>{lab}</div>"
                     f"<div class='stat-value'>{val}</div></div>", unsafe_allow_html=True)
    st.write("")

    colors = THEME   # one color: the grade is already on the x axis
    b1, b2 = st.columns(2, gap="large")
    with b1:
        f = go.Figure(go.Bar(x=bt["overall_grade"], y=bt["pct_beat_market"], marker_color=colors,
                             marker_cornerradius=4,
                             text=[f"{v:.0%}" for v in bt["pct_beat_market"]], textposition="outside",
                             textfont=dict(color=INK_2),
                             hovertemplate="Grade %{x}: %{y:.1%} beat the market<extra></extra>"))
        f.update_layout(title="Share that beat the market next year", yaxis_tickformat=".0%",
                        yaxis_range=[0, max(bt["pct_beat_market"]) * 1.2], height=320)
        st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    with b2:
        f = go.Figure(go.Bar(x=bt["overall_grade"], y=bt["avg_excess_return"],
                             marker_color=[THEME if v > 0 else RED for v in bt["avg_excess_return"]],
                             marker_cornerradius=4,
                             text=[f"{v:+.1%}" for v in bt["avg_excess_return"]], textposition="outside",
                             textfont=dict(color=INK_2),
                             hovertemplate="Grade %{x}: %{y:+.1%} vs market<extra></extra>"))
        lo_, hi_ = bt["avg_excess_return"].min(), bt["avg_excess_return"].max()
        f.update_layout(title="Average return vs market next year", yaxis_tickformat=".0%",
                        yaxis_range=[min(lo_, 0) * 1.35, max(hi_, 0) * 1.6], height=320)
        f.add_hline(y=0, line_color="#999", line_width=1)
        st.plotly_chart(f, width="stretch", config={"displayModeBar": False})

    if YEARLY is not None and "A_minus_F" in YEARLY:
        yv = YEARLY.dropna(subset=["A_minus_F"])
        f = go.Figure(go.Bar(x=yv["fiscal_year"].astype(int).astype(str), y=yv["A_minus_F"],
                             marker_color=[THEME if v > 0 else RED for v in yv["A_minus_F"]],
                             marker_cornerradius=4,
                             hovertemplate="%{x}: A beat F by %{y:+.1%}<extra></extra>"))
        f.add_hline(y=0, line_color="#999", line_width=1)
        f.update_layout(title="A minus F return gap, by year (green = A won, red = F won)", yaxis_tickformat=".0%",
                        height=300, xaxis_type="category")
        st.plotly_chart(f, width="stretch", config={"displayModeBar": False})

    with st.expander("Full backtest table"):
        st.dataframe(bt.style.format({"avg_excess_return": "{:+.1%}", "median_excess_return": "{:+.1%}",
                                      "pct_beat_market": "{:.1%}", "n": "{:,.0f}"}),
                     width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# Method
# --------------------------------------------------------------------------
with tab_method:
    st.markdown("## How the grades are built")
    st.markdown("""
| Category | Metric | Better when |
|---|---|---|
| Profitability | ROA (net income / average assets), with DuPont breakdown | Higher |
| Earnings quality | Accruals = (net income − operating cash flow) / average assets | Lower |
| Financial health | Altman Z score | Higher |
| Valuation | Earnings yield (1/PE) and book to market | Higher (cheaper) |
| Momentum | Past 12 month return minus the market | Higher |
""")
    st.markdown("<div class='muted'>Each metric is ranked against same industry, same year peers. "
                "Grades: A top 15%, B next 20%, C middle 30%, D next 20%, F bottom 15%. "
                "The overall grade is the logit model's probability of beating the market, "
                "graded with the same bands. Average assets and equity are the mean of this year and last year. "
                "Live grades on this site compare against 2 digit SIC industry benchmarks from the latest "
                "three fiscal years.</div>", unsafe_allow_html=True)

    st.markdown("<div class='section-title'>What the model learned (logit coefficients)</div>",
                unsafe_allow_html=True)
    coef = pd.Series({LABELS[k]: COEFS["logit"][k] for k in SCORES}).sort_values()
    f = go.Figure(go.Bar(x=coef.values, y=coef.index, orientation="h", marker_cornerradius=4,
                         marker_color=[THEME if v > 0 else RED for v in coef.values],
                         text=[f"{v:+.2f}" for v in coef.values], textposition="outside",
                         textfont=dict(color=INK_2),
                         hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    f.add_vline(x=0, line_color="#999", line_width=1)
    rng = max(abs(coef.values)) * 1.3
    f.update_layout(height=280, xaxis_range=[-rng, rng], xaxis_showgrid=True, xaxis_gridcolor=GRID,
                    yaxis_showgrid=False, margin=dict(l=8, r=8, t=10, b=8))
    st.plotly_chart(f, width="stretch", config={"displayModeBar": False})
    n_sig = sum(COEFS["logit_pvalues"][k] < 0.001 for k in SCORES)
    sig_txt = ("All coefficients are significant at p &lt; 0.001." if n_sig == len(SCORES)
               else f"{n_sig} of {len(SCORES)} coefficients are significant at p &lt; 0.001.")
    st.markdown("<div class='muted'>Green raises the odds of beating the market, red lowers them. "
                f"{sig_txt}</div>", unsafe_allow_html=True)

    st.write("")
    m1, m2, m3 = st.columns(3)
    for col, lab, val in [(m1, "Logit AUC (test)", f"{STATS['logit_auc_test']:.3f}"),
                          (m2, "OLS R² (test)", f"{STATS['ols_r2_test']:.3f}"),
                          (m3, "Test stocks that beat the market", f"{STATS['test_beat_rate']:.1%}")]:
        col.markdown(f"<div class='card kpi'><div class='stat-label'>{lab}</div>"
                     f"<div class='stat-value'>{val}</div></div>", unsafe_allow_html=True)
    st.write("")
    st.markdown("<div class='note'>Low R² is expected. Markets are largely efficient, so public accounting "
                "data explains only a small part of next year returns. What matters is whether the grade ranks "
                "stocks in the right order, which the Backtest tab shows.</div>", unsafe_allow_html=True)
    with st.expander("Full coefficient table (logit and OLS)"):
        coef_df = pd.DataFrame({"Logit coef": COEFS["logit"], "Logit p value": COEFS["logit_pvalues"],
                                "OLS coef": COEFS["ols"], "OLS p value": COEFS["ols_pvalues"]}).rename(index=LABELS)
        st.dataframe(coef_df.style.format("{:.4f}"), width="stretch")
