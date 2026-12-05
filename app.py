from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "orders.csv"
MODEL = ROOT / "models" / "loss_order_model.joblib"

st.set_page_config(
    page_title="Hidden Cost of Free Delivery",
    page_icon="🛵",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- EXECUTIVE DARK-PLUM / MAGENTA-GLOW & SERIOUS EDITORIAL STYLING ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* Deep Obsidian-Plum Canvas with Subtle Atmospheric Magenta Glow */
.stApp {
    background-color: #060309;
    background-image:
        radial-gradient(circle at 10% 24%, rgba(168, 22, 114, 0.32) 0%, rgba(88, 14, 78, 0.16) 28%, rgba(6, 3, 9, 0) 58%),
        radial-gradient(circle at 90% 86%, rgba(150, 20, 102, 0.24) 0%, rgba(76, 12, 68, 0.12) 30%, rgba(6, 3, 9, 0) 60%);
    background-attachment: fixed;
    color: #F3EFF7;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1240px;
}

/* Top Pill Metadata Bar */
.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.85rem;
}
.pill-badge {
    border: 1px solid rgba(255, 255, 255, 0.45);
    border-radius: 999px;
    padding: 0.38rem 1.25rem;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #EAE2F2;
    background: rgba(255, 255, 255, 0.03);
}

/* Hero Two-Column Layout */
.hero-grid {
    display: grid;
    grid-template-columns: 1.38fr 0.82fr;
    gap: 2.25rem;
    align-items: stretch;
    margin-bottom: 2.1rem;
}
@media (max-width: 920px) {
    .hero-grid {
        grid-template-columns: 1fr;
    }
}

.hero-left {
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.hero-title-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    margin-bottom: 0.1rem;
}

/* Serious Architectural Display Typography */
.title-outlined {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.5rem, 4.6vw, 3.85rem);
    font-weight: 700;
    line-height: 1.02;
    letter-spacing: -0.02em;
    text-transform: uppercase;
    color: transparent;
    -webkit-text-stroke: 1.5px rgba(255, 255, 255, 0.9);
    margin: 0;
}
.title-solid {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.6rem, 4.9vw, 4.15rem);
    font-weight: 700;
    line-height: 1.04;
    letter-spacing: -0.025em;
    text-transform: uppercase;
    color: #FFFFFF;
    margin: 0 0 1.1rem 0;
}

/* Crisp Architectural Year Pill */
.year-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #FFFFFF;
    color: #08040C;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    padding: 0.42rem 1.15rem;
    border-radius: 999px;
}

.hero-divider {
    height: 1px;
    width: 100%;
    background: linear-gradient(90deg, rgba(255,255,255,0.75) 0%, rgba(255,255,255,0.12) 100%);
    border: none;
    margin: 0.35rem 0 1.1rem 0;
}

.hero-subtitle {
    color: #CFC4DC;
    font-size: 0.98rem;
    line-height: 1.65;
    max-width: 600px;
    margin: 0;
}

/* Right Hero Panel: Executive Contribution Equation & Formula Card */
.formula-panel {
    border: 1px solid rgba(255, 255, 255, 0.24);
    border-radius: 16px;
    background: linear-gradient(160deg, rgba(24, 14, 34, 0.85) 0%, rgba(10, 6, 15, 0.92) 100%);
    padding: 1.45rem 1.55rem;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.5);
}
.formula-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    padding-bottom: 0.7rem;
    margin-bottom: 0.9rem;
}
.formula-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #E396C6;
}
.formula-status {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: #A798B8;
}
.formula-block {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    line-height: 1.65;
    color: #F3EFF7;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    margin-bottom: 0.9rem;
}
.formula-plus {
    color: #C48CE8;
    font-weight: 600;
}
.formula-minus {
    color: #EC93C5;
    font-weight: 600;
}
.formula-meta {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    font-size: 0.75rem;
    color: #B8ABC7;
}
.formula-meta div span {
    display: block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #8E7FA0;
    margin-bottom: 0.15rem;
}

/* Serious Pastel Lavender & Rose KPI Cards */
.metric-cards-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
@media (max-width: 900px) {
    .metric-cards-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
.pastel-card {
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    color: #0B0610;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.4);
    border: 1px solid rgba(255, 255, 255, 0.25);
}
.card-lavender {
    background: #C595E5;
}
.card-pink {
    background: #E899C6;
}
.card-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #1F112B;
    margin-bottom: 0.4rem;
}
.card-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #08040D;
    line-height: 1.15;
}
.card-sub {
    font-size: 0.74rem;
    font-weight: 500;
    color: #281636;
    margin-top: 0.35rem;
}

/* Clean Editorial Tab Bar */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
    background: rgba(255, 255, 255, 0.03);
    padding: 0.35rem;
    border-radius: 12px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin-bottom: 1.35rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    padding: 0.52rem 1.25rem !important;
    color: #CFC4DC !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    letter-spacing: 0.02em;
    border: none !important;
    background: transparent !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #C595E5 0%, #E899C6 100%) !important;
    color: #08040D !important;
    font-weight: 700 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: none !important;
}

/* Section Headers inside Tabs */
.section-pill-header {
    display: inline-block;
    border: 1px solid rgba(255, 255, 255, 0.38);
    border-radius: 999px;
    padding: 0.25rem 0.95rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #E396C6;
    margin-bottom: 0.55rem;
}
.section-heading {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #FFFFFF;
    margin-bottom: 1rem;
}

/* Structured Containers for Tables, Charts & Inputs */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 10, 22, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 14px;
    padding: 1.15rem;
}

/* Native Streamlit Metric Overrides (Tab 2 & Tab 3) */
div[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(232, 153, 198, 0.28);
    border-radius: 12px;
    padding: 0.95rem 1.15rem;
}
div[data-testid="stMetric"] label {
    color: #E899C6 !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-size: 0.7rem !important;
}
div[data-testid="stMetricValue"] {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

/* Inputs, Sliders & Selectboxes */
.stSelectbox label, .stNumberInput label, .stSlider label {
    color: #E5DCF0 !important;
    font-weight: 500 !important;
    font-size: 0.84rem !important;
}
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {
    background-color: rgba(255, 255, 255, 0.04) !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
}

/* Expander */
details[data-testid="stExpander"] {
    background: rgba(15, 10, 22, 0.75) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 12px !important;
}
details[data-testid="stExpander"] summary {
    color: #F3EFF7 !important;
    font-weight: 600 !important;
}

/* Footer Disclaimer */
.footer-note {
    margin-top: 1.75rem;
    padding: 0.8rem 1.2rem;
    border-radius: 10px;
    border: 1px solid rgba(255, 255, 255, 0.12);
    background: rgba(255, 255, 255, 0.02);
    color: #A798B8;
    font-size: 0.78rem;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# --- TOP METADATA BAR ---
st.markdown("""
<div class="top-bar">
    <div class="pill-badge">PROJECT DASHBOARD</div>
    <div class="pill-badge">UNIT ECONOMICS LAB</div>
</div>
""", unsafe_allow_html=True)

# --- HERO SECTION: LEFT DISPLAY HEADER + RIGHT UNIT ECONOMICS SPECIFICATION CARD ---
st.markdown("""
<div class="hero-grid">
    <div class="hero-left">
        <div class="hero-title-row">
            <h1 class="title-outlined">HIDDEN COST</h1>
            <span class="year-pill">2026</span>
        </div>
        <h1 class="title-solid">FREE DELIVERY</h1>
        <hr class="hero-divider"/>
        <p class="hero-subtitle">
            Order-level contribution margin analytics, leakage-aware loss-risk classification,
            and minimum-basket free-delivery policy simulation across synthetic quick-commerce orders.
        </p>
    </div>
    <div class="formula-panel">
        <div>
            <div class="formula-header">
                <span class="formula-tag">CONTRIBUTION MODEL</span>
                <span class="formula-status">LEAKAGE-AWARE · N = 4,000</span>
            </div>
            <div class="formula-block">
                CM = <span class="formula-plus">(Basket × Margin) + Fee</span><br/>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="formula-minus">− Delivery − Packaging</span><br/>
                &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span class="formula-minus">− Payment − Support − Discount</span>
            </div>
        </div>
        <div class="formula-meta">
            <div><span>Target Variable</span>Loss-Making Order (CM &lt; 0)</div>
            <div><span>Policy Lever</span>Min-Basket Threshold (₹)</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

if not MODEL.exists():
    st.warning("Model not found. Run `python train_model.py` in the project terminal first.")
    st.stop()

df = pd.read_csv(DATA)
model = joblib.load(MODEL)

# --- PORTFOLIO METRICS IN PASTEL LAVENDER & ROSE CARDS ---
total = len(df)
loss_count = int(df.loss_making_order.sum())
loss_rate = df.loss_making_order.mean() * 100
avg_contrib = df.contribution_margin_inr.mean()
total_contrib = df.contribution_margin_inr.sum()
free_share = df.free_delivery.mean() * 100

st.markdown(f"""
<div class="metric-cards-grid">
    <div class="pastel-card card-lavender">
        <div class="card-label">ORDERS ANALYSED</div>
        <div class="card-value">{total:,}</div>
        <div class="card-sub">{free_share:.1f}% free-delivery share</div>
    </div>
    <div class="pastel-card card-pink">
        <div class="card-label">LOSS-MAKING ORDERS</div>
        <div class="card-value">{loss_rate:.1f}%</div>
        <div class="card-sub">{loss_count:,} negative-margin orders</div>
    </div>
    <div class="pastel-card card-lavender">
        <div class="card-label">AVG CONTRIBUTION</div>
        <div class="card-value">₹{avg_contrib:,.2f}</div>
        <div class="card-sub">Per-order unit margin</div>
    </div>
    <div class="pastel-card card-pink">
        <div class="card-label">TOTAL CONTRIBUTION</div>
        <div class="card-value">₹{total_contrib:,.0f}</div>
        <div class="card-sub">Net portfolio contribution</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- MAIN INTERACTIVE TABS ---
tab1, tab2, tab3 = st.tabs([
    "01 · Explore Order Economics",
    "02 · Predict an Order",
    "03 · Free-Delivery Simulator"
])

with tab1:
    st.markdown('<div class="section-pill-header">DIAGNOSTIC BREAKDOWN</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Where does contribution get squeezed?</div>', unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            by_free = (
                df.groupby("free_delivery")
                .agg(
                    orders=("order_id", "count"),
                    avg_contribution=("contribution_margin_inr", "mean"),
                    loss_rate=("loss_making_order", "mean"),
                )
                .reset_index()
            )
            by_free["delivery_policy"] = by_free.free_delivery.map({0: "Paid delivery", 1: "Free delivery"})
            st.markdown("**Free versus paid delivery**")
            st.dataframe(
                by_free[["delivery_policy", "orders", "avg_contribution", "loss_rate"]]
                .rename(columns={"avg_contribution": "avg contribution (₹)", "loss_rate": "loss rate"})
                .round(3),
                hide_index=True,
                use_container_width=True,
            )
    with b:
        with st.container(border=True):
            zone = (
                df.groupby("zone")
                .agg(
                    avg_contribution=("contribution_margin_inr", "mean"),
                    loss_rate=("loss_making_order", "mean"),
                )
                .sort_values("loss_rate", ascending=False)
            )
            st.markdown("**Economics by delivery zone**")
            st.dataframe(zone.round(3), use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("**Contribution margin distribution (₹ bands)**")
            dist_series = (
                df.assign(
                    margin_band=pd.cut(
                        df.contribution_margin_inr,
                        [-1000, -50, 0, 50, 100, 200, 10000],
                    ).astype(str)
                )
                .groupby("margin_band", observed=False)
                .size()
            )
            st.bar_chart(dist_series, color="#C595E5")

    with c_right:
        with st.container(border=True):
            st.markdown("**Average contribution by order value (₹)**")
            bins = pd.cut(df.order_value_inr, [0, 200, 400, 600, 800, 1200, 2000, 3000]).astype(str)
            val_series = df.groupby(bins, observed=False).contribution_margin_inr.mean()
            st.line_chart(val_series, color="#E899C6")

with tab2:
    st.markdown('<div class="section-pill-header">ML RISK SCORING</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Test a hypothetical order</div>', unsafe_allow_html=True)

    with st.container(border=True):
        x1, x2, x3 = st.columns(3)
        with x1:
            order = st.number_input("Basket value (₹)", min_value=50.0, max_value=5000.0, value=299.0, step=10.0)
            distance = st.slider("Delivery distance (km)", 0.5, 15.0, 3.0, 0.5)
            items = st.slider("Number of items", 1, 30, 5)
        with x2:
            zone = st.selectbox("Zone", ["Dense Urban", "Residential", "Outer Zone"])
            daypart = st.selectbox("Time of day", ["Breakfast", "Lunch", "Evening", "Late Night"])
            mode = st.selectbox("Delivery mode", ["Standard", "Express"])
        with x3:
            free = st.selectbox("Free delivery?", ["Yes", "No"])
            fee = st.number_input("Delivery fee charged (₹)", 0.0, 150.0, 0.0 if free == "Yes" else 30.0)
            discount = st.number_input("Platform-funded discount (₹)", 0.0, 300.0, 20.0)
            margin = st.slider("Product margin (%)", 10, 45, 24) / 100

    # Predictors only: costs are not supplied to the classifier.
    sample = pd.DataFrame([{
        "order_value_inr": order,
        "delivery_distance_km": distance,
        "items_count": items,
        "zone": zone,
        "daypart": daypart,
        "delivery_mode": mode,
        "free_delivery": 1 if free == "Yes" else 0,
        "delivery_fee_inr": fee,
        "discount_subsidy_inr": discount,
        "product_margin_pct": margin,
    }])
    risk = float(model.predict_proba(sample)[0, 1])

    # Transparent illustrative cost estimate for a scenario calculation.
    delivery_cost = 19 + distance * 5.2 + (17 if mode == "Express" else 0) + (12 if zone == "Outer Zone" else 0)
    packaging = 5 + items * 1.15
    payment = order * 0.018 + 2
    support = 2.5
    contribution = order * margin + fee - delivery_cost - packaging - payment - support - discount

    p1, p2, p3 = st.columns(3)
    p1.metric("Predicted loss risk", f"{risk * 100:.1f}%")
    p2.metric("Estimated contribution", f"₹{contribution:,.2f}")
    p3.metric("Estimated delivery cost", f"₹{delivery_cost:,.2f}")

    if contribution < 0:
        st.error("This scenario has negative estimated contribution.")
    else:
        st.success("This scenario has positive estimated contribution.")

    st.caption(
        "The classifier estimates loss risk from order attributes. The contribution estimate uses the "
        "transparent cost assumptions shown in the project README; neither is a real platform quote."
    )

with tab3:
    st.markdown('<div class="section-pill-header">COUNTERFACTUAL ENGINE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">What if we change the free-delivery threshold?</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.write("This is a policy simulation on the sample dataset, not a causal experiment.")
        sc1, sc2 = st.columns(2)
        with sc1:
            threshold = st.slider("Minimum basket value for free delivery (₹)", 100, 1500, 499, 25)
        with sc2:
            fee_after = st.slider("Delivery fee below threshold (₹)", 10, 100, 35, 5)

    # Counterfactual policy: charge fee below threshold, otherwise keep free.
    sim_fee = np.where(df.order_value_inr < threshold, fee_after, 0)
    simulated = df.contribution_margin_inr + sim_fee - df.delivery_fee_inr
    before = df.contribution_margin_inr.sum()
    after = simulated.sum()

    s1, s2, s3 = st.columns(3)
    s1.metric("Current total contribution", f"₹{before:,.0f}")
    s2.metric("Simulated total contribution", f"₹{after:,.0f}", f"₹{after - before:,.0f}")
    s3.metric("Orders below threshold", f"{(df.order_value_inr < threshold).mean() * 100:.1f}%")

    st.write("Simulated policy adds the selected fee only to orders below the basket threshold. It assumes order demand and basket size do not change.")
    st.info("Real customers may abandon carts or change basket size when fees change. A real policy decision needs an experiment (A/B test), not this simple simulation.")

st.divider()
with st.expander("Model evaluation and feature importance"):
    mp = ROOT / "models" / "model_metrics.csv"
    ip = ROOT / "models" / "feature_importance.csv"
    if mp.exists():
        st.dataframe(pd.read_csv(mp).round(3), hide_index=True, use_container_width=True)
    if ip.exists():
        st.write("Permutation importance (predictive association, not causation)")
        st.bar_chart(pd.read_csv(ip).head(10).set_index("feature"), color="#C595E5")

st.markdown("""
<div class="footer-note">
    Learning prototype · Dataset is synthetic and does not represent Swiggy, Blinkit, Zepto, or any real company.
</div>
""", unsafe_allow_html=True)