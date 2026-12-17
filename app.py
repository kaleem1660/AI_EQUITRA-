"""EQUITRA X - AI-Powered Equity Intelligence (educational demo).
Market data is SIMULATED to stand in for a licensed PSX feed (licence assumed for the demo).
Not financial advice."""
import xml.etree.ElementTree as ET
from urllib.parse import quote
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go
import requests, streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="EQUITRA X", page_icon="📈", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.2rem}
.hero{background:linear-gradient(90deg,#0f2a4a,#1d6f8f);padding:16px 24px;border-radius:12px;color:#fff;margin-bottom:10px}
.hero h1{margin:0;font-size:1.7rem;color:#fff}.hero p{margin:0;opacity:.85}
.sig{padding:16px;border-radius:12px;font-weight:800;font-size:1.8rem;text-align:center;color:#fff}
</style>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ sample data (PKR mn)
COLS = ["ticker", "name", "sector", "price", "eps", "dps", "revenue", "assets", "equity", "debt", "shares_mn", "growth", "beta"]
DF = pd.DataFrame([
    ("OGDC", "Oil & Gas Development Co", "Energy", 215, 38.5, 16, 420000, 1100000, 900000, 20000, 4300, .04, .9),
    ("PPL", "Pakistan Petroleum", "Energy", 160, 30, 7, 250000, 800000, 600000, 15000, 2720, .04, .95),
    ("HBL", "Habib Bank Ltd", "Banking", 190, 33, 12, 260000, 5000000, 330000, 150000, 1467, .05, 1.1),
    ("MCB", "MCB Bank Ltd", "Banking", 300, 45, 20, 190000, 3100000, 280000, 80000, 1185, .05, 1.0),
    ("LUCK", "Lucky Cement", "Cement", 1050, 130, 40, 290000, 420000, 250000, 60000, 292, .06, 1.2),
    ("ENGRO", "Engro Corporation", "Fertilizer", 320, 35, 12, 280000, 700000, 280000, 220000, 576, .05, 1.05),
    ("FFC", "Fauji Fertilizer Co", "Fertilizer", 410, 40, 30, 200000, 330000, 110000, 30000, 1272, .03, .8),
    ("HUBC", "Hub Power Co", "Power", 140, 22, 8, 120000, 500000, 200000, 120000, 1297, .04, 1.0),
], columns=COLS).set_index("ticker")
DF["net_income"] = DF.eps * DF.shares_mn
DF["pe"] = DF.price / DF.eps
DF["roe"] = DF.net_income / DF.equity
DF["de"] = DF.debt / DF.equity
DF["yield"] = DF.dps / DF.price
TICKERS = list(DF.index)


@st.cache_data
def history(t, days=260):
    """Simulated daily OHLCV ending at the sample price."""
    rng = np.random.default_rng(sum(map(ord, t)))
    p = np.cumprod(1 + rng.normal(0.0004, 0.017, days))
    close = pd.Series(p / p[-1] * DF.loc[t, "price"], index=pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days))
    open_ = close.shift(1).fillna(close.iloc[0])
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, .006, days)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, .006, days)))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": rng.integers(2e5, 5e6, days)})


def rsi(s, n=14):
    d = s.diff()
    return 100 - 100 / (1 + d.clip(lower=0).rolling(n).mean() / (-d.clip(upper=0)).rolling(n).mean())


POS = ["profit", "growth", "surge", "record", "gain", "rise", "dividend", "upgrade", "beat", "expansion", "rally", "strong"]
NEG = ["loss", "fall", "drop", "decline", "fraud", "probe", "default", "downgrade", "slump", "crisis", "penalty", "weak", "shutdown"]


@st.cache_data(ttl=900)
def get_news(query):
    """Live Google News RSS; falls back to demo headlines if offline."""
    try:
        url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-PK&gl=PK&ceid=PK:en"
        root = ET.fromstring(requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"}).content)
        items = [(i.findtext("title"), i.findtext("link"), (i.findtext("pubDate") or "")[:16], i.findtext("source") or "Google News")
                 for i in root.iter("item")][:8]
        if items:
            return items, "Live: Google News RSS"
    except Exception:
        pass
    demo = [f"{query}: quarterly profit growth beats expectations", f"{query} announces dividend and expansion plan",
            f"Analysts watch {query} amid market volatility"]
    return [(d, "#", "demo", "Demo") for d in demo], "Demo headlines (no internet)"


def sentiment(titles):
    s = sum(sum(w in t.lower() for w in POS) - sum(w in t.lower() for w in NEG) for t in titles)
    return int(np.clip(s, -3, 3))


def analyse(t, use_news=True, r=0.16):
    """Rule-based scoring engine behind the AI Advisor (educational signal, not advice)."""
    x, c = DF.loc[t], history(t).close
    ddm = x.dps * (1 + x.growth) / (r - x.growth)
    up = ddm / x.price - 1
    rs, m50, m200 = rsi(c).iloc[-1], c.rolling(50).mean().iloc[-1], c.rolling(200).mean().iloc[-1]
    items, src = get_news(f"{x['name']} Pakistan") if use_news else ([], "")
    sen = sentiment([i[0] for i in items])
    sc, why = 0, []

    def add(p, txt):
        nonlocal sc
        sc += p
        why.append(("✅ " if p > 0 else "⚠️ " if p < 0 else "➖ ") + txt)
    add(2 if up > .15 else 1 if up > 0 else -2 if up < -.15 else -1, f"DDM value PKR {ddm:,.0f} vs price {x.price:,.0f} ({up:+.0%})")
    med = DF.pe.median()
    add(1 if x.pe < med * .9 else -1 if x.pe > med * 1.2 else 0, f"P/E {x.pe:.1f} vs universe median {med:.1f}")
    add(1 if x.roe > .15 else -1 if x.roe < .08 else 0, f"ROE {x.roe:.1%}")
    add(-1 if x.de > 1.5 else 0, f"Debt/Equity {x.de:.2f}")
    add(1 if rs < 30 else -1 if rs > 70 else 0, f"RSI {rs:.0f} ({'oversold' if rs < 30 else 'overbought' if rs > 70 else 'neutral'})")
    add(1 if c.iloc[-1] > m50 > m200 else -1 if c.iloc[-1] < m50 < m200 else 0, "Trend: price vs 50/200-day averages")
    if use_news:
        add(int(np.sign(sen)), f"News sentiment score {sen:+d} ({src})")
    sig = "BUY" if sc >= 3 else "SELL" if sc <= -2 else "HOLD"
    return dict(signal=sig, score=sc, why=why, ddm=ddm, upside=up, rsi=rs, news=items, src=src)


COLOR = {"BUY": "#1b9e5a", "HOLD": "#d9a400", "SELL": "#d64545"}
st.session_state.setdefault("hold", [{"ticker": "OGDC", "qty": 500, "cost": 190.0}, {"ticker": "HBL", "qty": 300, "cost": 170.0},
                                      {"ticker": "LUCK", "qty": 50, "cost": 980.0}])
st.session_state.setdefault("chat", [])

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 📈 EQUITRA X")
st.sidebar.caption("Intelligent Investing. Informed Decisions.")
PAGE = st.sidebar.radio("Navigate", ["Dashboard", "Company Intelligence", "Financial Analysis", "Valuation", "Stock Screener",
                                     "Technical Analysis", "Portfolio & Risk", "Revenue Simulation", "AI Advisor"])
CO = st.sidebar.selectbox("Company", TICKERS, format_func=lambda t: f"{t} - {DF.loc[t, 'name']}")
st.sidebar.warning("Educational prototype. Not financial advice. No real trading.")
st.sidebar.caption("Data: simulated stand-in for a licensed PSX feed (licence assumed for demo).")
st.markdown(f"<div class='hero'><h1>EQUITRA X</h1><p>AI-Powered Equity Intelligence &amp; Wealth Technology Platform | {PAGE}</p></div>",
            unsafe_allow_html=True)

# ------------------------------------------------------------------ pages
if PAGE == "Dashboard":
    sigs = {t: analyse(t, use_news=False) for t in TICKERS}
    chg = {t: history(t).close.iloc[-1] / history(t).close.iloc[-21] - 1 for t in TICKERS}
    a, b, c, d = st.columns(4)
    a.metric("Companies tracked", len(DF))
    b.metric("Median P/E", f"{DF.pe.median():.1f}")
    c.metric("Avg dividend yield", f"{DF['yield'].mean():.1%}")
    d.metric("BUY signals", sum(s["signal"] == "BUY" for s in sigs.values()))
    tbl = DF[["name", "sector", "price", "pe", "roe", "yield"]].copy()
    tbl["1M %"] = pd.Series(chg) * 100
    tbl["Signal"] = pd.Series({t: s["signal"] for t, s in sigs.items()})
    st.subheader("Market overview (sample data)")
    st.dataframe(tbl.style.format({"price": "{:,.1f}", "pe": "{:.1f}", "roe": "{:.1%}", "yield": "{:.1%}", "1M %": "{:+.1f}"}), width="stretch")
    l, r = st.columns(2)
    l.plotly_chart(px.bar(tbl.reset_index(), x="ticker", y="1M %", color="1M %", color_continuous_scale="RdYlGn", title="1-month change"), width="stretch")
    r.plotly_chart(px.treemap(DF.reset_index(), path=["sector", "ticker"], values="net_income", title="Sector map by net income"), width="stretch")
    st.subheader("Watchlist")
    watch = st.multiselect("Pick companies", TICKERS, default=["OGDC", "LUCK"])
    for t in watch:
        st.write(f"**{t}** PKR {DF.loc[t, 'price']:,.1f} | signal: {sigs[t]['signal']}")

elif PAGE == "Company Intelligence":
    x = DF.loc[CO]
    st.subheader(f"{x['name']} ({CO}) | {x.sector}")
    cols = st.columns(5)
    for col, (k, v) in zip(cols, [("Price", f"PKR {x.price:,.1f}"), ("EPS", f"{x.eps:.1f}"), ("P/E", f"{x.pe:.1f}"),
                                  ("Div. yield", f"{x['yield']:.1%}"), ("Beta", f"{x.beta:.2f}")]):
        col.metric(k, v)
    st.plotly_chart(px.line(history(CO).close, title=f"{CO} price (simulated)"), width="stretch")
    items, src = get_news(f"{x['name']} Pakistan")
    st.subheader("Latest news & market information")
    st.caption(f"Source: {src}")
    for title, link, date, source in items:
        s = sentiment([title])
        st.markdown(f"{'🟢' if s > 0 else '🔴' if s < 0 else '⚪'} [{title}]({link})  \n<small>{source} | {date}</small>", unsafe_allow_html=True)
    q = quote(f"{x['name']} PSX")
    st.markdown(f"[Google Search](https://www.google.com/search?q={q}) | [Google Finance](https://www.google.com/finance/?q={CO}) | [PSX data portal](https://dps.psx.com.pk/)")

elif PAGE == "Financial Analysis":
    x = DF.loc[CO]
    st.caption("Inputs are prefilled from sample data. Edit them to see ratios update (PKR mn).")
    a, b, c = st.columns(3)
    rev = a.number_input("Revenue", 1.0, value=float(x.revenue))
    ni = a.number_input("Net income", value=float(x.net_income))
    assets = b.number_input("Total assets", 1.0, value=float(x.assets))
    eq = b.number_input("Equity", 1.0, value=float(x.equity))
    debt = c.number_input("Debt", 0.0, value=float(x.debt))
    ca = c.number_input("Current assets", 1.0, value=float(x.assets) * .3)
    cl = c.number_input("Current liabilities", 1.0, value=float(x.assets) * .2)
    shares = a.number_input("Shares (mn)", 0.1, value=float(x.shares_mn))
    price = b.number_input("Share price (PKR)", 0.1, value=float(x.price))
    eps = ni / shares
    ratios = {"Net margin": ni / rev, "ROA": ni / assets, "ROE": ni / eq, "Debt/Equity": debt / eq, "Current ratio": ca / cl,
              "Asset turnover": rev / assets, "EPS (PKR)": eps, "P/E": price / eps if eps > 0 else float("nan"), "P/B": price / (eq / shares)}
    if eps <= 0:
        st.error("Negative EPS: P/E is not meaningful.")
    st.dataframe(pd.DataFrame({"Value": ratios}).style.format("{:.3f}"), width="stretch")
    st.plotly_chart(px.bar(x=list(ratios)[:3], y=[ratios[k] * 100 for k in list(ratios)[:3]], labels={"x": "", "y": "%"}, title="Profitability (%)"), width="stretch")
    with st.expander("What do these mean?"):
        st.markdown("**Net margin** = profit per rupee of sales. **ROA/ROE** = return on assets / shareholders' equity. "
                    "**Debt/Equity** = leverage. **Current ratio** = short-term liquidity. **P/E, P/B** = how much the market pays for earnings / book value.")

elif PAGE == "Valuation":
    x = DF.loc[CO]
    t1, t2, t3 = st.tabs(["DDM (Gordon Growth)", "FCFE", "Relative (P/E)"])
    with t1:
        dps = st.number_input("Current dividend/share (PKR)", 0.0, value=float(x.dps))
        g = st.slider("Growth %", 0.0, 12.0, float(x.growth * 100)) / 100
        r = st.slider("Required return %", 5.0, 30.0, 16.0) / 100
        if r <= g:
            st.error("Required return must exceed growth.")
        else:
            v = dps * (1 + g) / (r - g)
            st.metric("Intrinsic value", f"PKR {v:,.1f}", f"{v / x.price - 1:+.1%} vs market {x.price:,.1f}")
            gs, rs_ = np.arange(0.01, 0.09, 0.01), np.arange(0.12, 0.22, 0.02)
            z = [[dps * (1 + gg) / (rr - gg) for gg in gs] for rr in rs_]
            st.plotly_chart(px.imshow(z, x=[f"{k:.0%}" for k in gs], y=[f"{k:.0%}" for k in rs_], labels=dict(x="Growth", y="Required return", color="Value"),
                                      text_auto=".0f", title="Sensitivity: value per share"), width="stretch")
    with t2:
        f = st.number_input("FCFE next year (PKR mn)", value=float(x.net_income * .7))
        g2 = st.slider("FCFE growth %", 0.0, 12.0, 5.0) / 100
        r2 = st.slider("Cost of equity %", 5.0, 30.0, 16.0, key="r2") / 100
        if r2 > g2:
            st.metric("Value per share", f"PKR {f / (r2 - g2) / x.shares_mn:,.1f}")
        else:
            st.error("Cost of equity must exceed growth.")
    with t3:
        pe = st.slider("Target P/E", 3.0, 25.0, float(DF.pe.median()))
        st.metric("Fair price", f"PKR {pe * x.eps:,.1f}", f"{pe * x.eps / x.price - 1:+.1%}")

elif PAGE == "Stock Screener":
    a, b, c = st.columns(3)
    sectors = a.multiselect("Sector", sorted(DF.sector.unique()), default=sorted(DF.sector.unique()))
    pe_max = b.slider("Max P/E", 1.0, 30.0, 30.0)
    roe_min = c.slider("Min ROE %", 0, 40, 0) / 100
    de_max = a.slider("Max Debt/Equity", 0.0, 3.0, 3.0)
    y_min = b.slider("Min dividend yield %", 0.0, 15.0, 0.0) / 100
    px_max = c.number_input("Max price (PKR)", 1.0, value=2000.0)
    res = DF[DF.sector.isin(sectors) & (DF.pe <= pe_max) & (DF.roe >= roe_min) & (DF.de <= de_max) & (DF["yield"] >= y_min) & (DF.price <= px_max)]
    st.write(f"**{len(res)}** companies match")
    st.dataframe(res[["name", "sector", "price", "pe", "roe", "de", "yield"]].style.format(
        {"price": "{:,.1f}", "pe": "{:.1f}", "roe": "{:.1%}", "de": "{:.2f}", "yield": "{:.1%}"}), width="stretch")
    st.download_button("Download CSV", res.to_csv().encode(), "screener.csv")

elif PAGE == "Technical Analysis":
    h = history(CO)
    n = st.slider("Days shown", 60, 260, 180)
    c = h.close
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    h2 = h.tail(n)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[.55, .22, .23], vertical_spacing=.03)
    fig.add_trace(go.Candlestick(x=h2.index, open=h2.open, high=h2.high, low=h2.low, close=h2.close, name="Price"), 1, 1)
    for w in (20, 50):
        fig.add_trace(go.Scatter(x=h2.index, y=c.rolling(w).mean().tail(n), name=f"MA{w}"), 1, 1)
    fig.add_trace(go.Scatter(x=h2.index, y=rsi(c).tail(n), name="RSI"), 2, 1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.add_trace(go.Scatter(x=h2.index, y=macd.tail(n), name="MACD"), 3, 1)
    fig.add_trace(go.Scatter(x=h2.index, y=macd.ewm(span=9).mean().tail(n), name="Signal"), 3, 1)
    fig.update_layout(height=700, xaxis_rangeslider_visible=False, title=f"{CO} (simulated prices)")
    st.plotly_chart(fig, width="stretch")

elif PAGE == "Portfolio & Risk":
    with st.form("add", clear_on_submit=True):
        a, b, c = st.columns(3)
        t, q, cost = a.selectbox("Ticker", TICKERS), b.number_input("Quantity", 1, value=100), c.number_input("Buy price", 0.1, value=100.0)
        if st.form_submit_button("Add holding"):
            st.session_state.hold.append({"ticker": t, "qty": q, "cost": cost})
    h = pd.DataFrame(st.session_state.hold)
    if h.empty:
        st.info("Add a holding to begin.")
    else:
        h["price"] = h.ticker.map(DF.price)
        h["value"], h["invested"] = h.qty * h.price, h.qty * h.cost
        h["P/L"] = h.value - h.invested
        h["P/L %"] = h["P/L"] / h.invested * 100
        a, b, c = st.columns(3)
        a.metric("Invested", f"PKR {h.invested.sum():,.0f}")
        b.metric("Market value", f"PKR {h.value.sum():,.0f}")
        c.metric("Unrealised P/L", f"PKR {h['P/L'].sum():,.0f}", f"{h['P/L'].sum() / h.invested.sum():+.1%}")
        st.dataframe(h.style.format({"price": "{:,.1f}", "value": "{:,.0f}", "invested": "{:,.0f}", "P/L": "{:,.0f}", "P/L %": "{:+.1f}"}), width="stretch")
        g = h.groupby("ticker").value.sum()
        w = g / g.sum()
        rets = pd.DataFrame({k: history(k).close.pct_change() for k in g.index}).dropna()
        pr = (rets * w).sum(axis=1)
        curve = (1 + pr).cumprod()
        mdd = (curve / curve.cummax() - 1).min()
        beta = float((w * DF.loc[g.index, "beta"]).sum())
        st.subheader("Risk intelligence")
        a, b, c, d = st.columns(4)
        a.metric("Annual volatility", f"{pr.std() * np.sqrt(252):.1%}")
        b.metric("Portfolio beta", f"{beta:.2f}")
        c.metric("Max drawdown (1y)", f"{mdd:.1%}")
        d.metric("1-day VaR 95%", f"PKR {1.65 * pr.std() * g.sum():,.0f}")
        hhi = float((w ** 2).sum())
        (st.warning if hhi > .4 else st.success)(f"Concentration (HHI) {hhi:.2f}: " + ("concentrated, consider diversifying." if hhi > .4 else "reasonably diversified."))
        l, r = st.columns(2)
        l.plotly_chart(px.pie(values=g.values, names=g.index, title="Allocation"), width="stretch")
        r.plotly_chart(px.line(curve, title="Portfolio growth of 1.0 (simulated)"), width="stretch")
        if st.button("Clear portfolio"):
            st.session_state.hold = []
            st.rerun()

elif PAGE == "Revenue Simulation":
    a, b, c = st.columns(3)
    subs0 = a.number_input("Premium subscribers (start)", 0, value=200)
    price = a.number_input("Monthly price (PKR)", 0, value=1500)
    growth = a.slider("Monthly new-user growth %", 0.0, 30.0, 10.0) / 100
    churn = b.slider("Monthly churn %", 0.0, 20.0, 3.0) / 100
    inst0 = b.number_input("Institutions (start)", 0, value=2)
    inst_add = b.number_input("New institutions / month", 0, value=1)
    fee = b.number_input("Institution fee (PKR)", 0, value=25000)
    cac = c.number_input("CAC (PKR)", 0, value=1200)
    cost_in = {k: c.number_input(k, 0, value=v) for k, v in {"Cloud hosting": 250000, "Data licensing": 300000, "Salaries": 500000, "Compliance": 150000, "Marketing": 200000}.items()}
    rows, s = [], subs0
    for m in range(1, 13):
        new = s * growth
        s = s + new - s * churn
        inst = inst0 + inst_add * (m - 1)
        rev = s * price + inst * fee
        cost = sum(cost_in.values()) + new * cac
        rows.append({"Month": m, "Subscribers": round(s), "Institutions": inst, "Revenue": rev, "Costs": cost, "Profit": rev - cost})
    sim = pd.DataFrame(rows)
    sim["Cumulative"] = sim.Profit.cumsum()
    arpu = (sim.Revenue.iloc[-1]) / max(sim.Subscribers.iloc[-1], 1)
    a, b, c, d = st.columns(4)
    a.metric("Month-12 MRR", f"PKR {sim.Revenue.iloc[-1]:,.0f}")
    b.metric("Month-12 profit", f"PKR {sim.Profit.iloc[-1]:,.0f}")
    c.metric("Subscriber LTV", f"PKR {price / churn:,.0f}" if churn > 0 else "n/a")
    be = sim[sim.Profit > 0].Month
    d.metric("Break-even month", int(be.iloc[0]) if len(be) else "Not in 12 months")
    st.plotly_chart(px.line(sim, x="Month", y=["Revenue", "Costs", "Profit"], markers=True, title="12-month projection (PKR)"), width="stretch")
    st.dataframe(sim.style.format({"Revenue": "{:,.0f}", "Costs": "{:,.0f}", "Profit": "{:,.0f}", "Cumulative": "{:,.0f}"}), width="stretch")
    st.download_button("Download projection", sim.to_csv(index=False).encode(), "revenue_simulation.csv")

else:  # AI Advisor
    a = analyse(CO)
    x = DF.loc[CO]
    l, r = st.columns([1, 2])
    l.markdown(f"<div class='sig' style='background:{COLOR[a['signal']]}'>{a['signal']}<br><small>score {a['score']:+d}</small></div>", unsafe_allow_html=True)
    l.caption(f"{x['name']} @ PKR {x.price:,.1f}")
    r.markdown("**Why this signal**")
    for w_ in a["why"]:
        r.write(w_)
    st.info("Educational signal from a transparent rule-based model (valuation, fundamentals, technicals, news). "
            "It is not personalised advice; you make the final decision through a licensed broker.")
    with st.expander("Latest headlines used"):
        for t_, lk, d_, s_ in a["news"]:
            st.markdown(f"- [{t_}]({lk}) ({s_}, {d_})")

    def answer(q):
        ctx = (f"Company {x['name']} ({CO}), price {x.price}, P/E {x.pe:.1f}, ROE {x.roe:.1%}, D/E {x.de:.2f}, dividend yield {x['yield']:.1%}. "
               f"Model signal {a['signal']} (score {a['score']}). Reasons: {'; '.join(a['why'])}. Headlines: {'; '.join(i[0] for i in a['news'][:5])}")
        try:
            key = st.secrets["ANTHROPIC_API_KEY"]
            resp = requests.post("https://api.anthropic.com/v1/messages", timeout=30,
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                                 json={"model": "claude-sonnet-5-5", "max_tokens": 600,
                                       "system": "You are EQUITRA X's educational equity analyst for the Pakistan Stock Exchange. Use only the context given, explain simply, "
                                                 "state uncertainty, and remind that this is not financial advice.",
                                       "messages": [{"role": "user", "content": f"{ctx}\n\nQuestion: {q}"}]})
            return resp.json()["content"][0]["text"]
        except Exception:
            pass
        ql = q.lower()
        top = "\n".join(a["why"][:4])
        if any(k in ql for k in ["buy", "sell", "hold", "invest", "should"]):
            return f"Model view on **{CO}: {a['signal']}** (score {a['score']:+d}).\n\n{top}\n\nThis is educational, not advice. Check your risk tolerance and time horizon first."
        if "risk" in ql:
            return f"{CO} beta is {x.beta:.2f}, debt/equity {x.de:.2f}, RSI {a['rsi']:.0f}. Higher beta and leverage mean bigger swings."
        if "dividend" in ql:
            return f"{CO} pays PKR {x.dps} per share, a {x['yield']:.1%} yield. DDM value is PKR {a['ddm']:,.0f} ({a['upside']:+.0%} vs price)."
        if "news" in ql:
            return "Latest headlines:\n" + "\n".join(f"- {i[0]}" for i in a["news"][:5])
        return f"{x['name']}: P/E {x.pe:.1f}, ROE {x.roe:.1%}, signal {a['signal']}. Ask me about buy/sell, risk, dividends or news."
    st.subheader(f"Ask the AI about {CO}")
    for role, msg in st.session_state.chat:
        st.chat_message(role).write(msg)
    if q := st.chat_input("e.g. Should I buy, sell or hold? What are the risks?"):
        st.chat_message("user").write(q)
        ans = answer(q)
        st.chat_message("assistant").write(ans)
        st.session_state.chat += [("user", q), ("assistant", ans)]
