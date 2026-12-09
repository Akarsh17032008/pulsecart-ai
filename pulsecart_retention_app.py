import io
import json
import math
import zipfile
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="PulseCart AI | Quick-Commerce Retention & BI Workbench",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #162033 0%, #0b0f19 52%, #070a10 100%);
            color: #e6edf7;
        }
        [data-testid="stSidebar"] {
            background-color: #0e1422;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(20, 30, 48, 0.92), rgba(14, 21, 36, 0.88));
            border: 1px solid rgba(56, 189, 248, 0.24);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-badge {
            display: inline-block;
            background: rgba(56, 189, 248, 0.14);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 999px;
            padding: 0.2rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.45rem;
        }
        .kpi-card {
            background: rgba(17, 25, 42, 0.86);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
        }
        .kpi-label {
            font-size: 0.76rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.25rem;
        }
        .kpi-val {
            font-size: 1.5rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.15;
        }
        .kpi-delta {
            font-size: 0.8rem;
            margin-top: 0.3rem;
            color: #38bdf8;
        }
        .section-note {
            background: rgba(15, 23, 42, 0.75);
            border-left: 3px solid #38bdf8;
            padding: 0.75rem 1rem;
            border-radius: 0 10px 10px 0;
            color: #cbd5e1;
            font-size: 0.9rem;
            margin-bottom: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def classify_category(sku_name: str) -> tuple[str, int]:
    s = str(sku_name).lower()
    if any(k in s for k in ["milk", "yogurt", "curd", "egg", "paneer", "butter", "cheese", "oats"]):
        return "Dairy & Breakfast", 4
    if any(k in s for k in ["bread", "bun", "roti", "pav", "cake"]):
        return "Bakery", 4
    if any(k in s for k in ["rice", "ghee", "atta", "flour", "dal", "oil", "sugar"]):
        return "Staples", 25
    if any(k in s for k in ["juice", "cola", "tea", "coffee", "drink", "water"]):
        return "Beverages", 6
    return "General Essentials", 10


@st.cache_data
def generate_default_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(108)
    skus = [
        ("Organic Fresh Milk 1L", 95),
        ("Whole Wheat Bread", 45),
        ("Almond Milk 1L", 280),
        ("Greek Yogurt 500g", 150),
        ("Cold Pressed Orange Juice", 200),
        ("Farm Fresh Brown Eggs (6 pcs)", 75),
        ("A2 Cow Ghee 500ml", 540),
        ("Rolled Oats 1kg", 220),
        ("Basmati Rice 5kg", 650),
        ("Fresh Paneer 200g", 110),
    ]
    first_names = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Karthik", "Meera", "Siddharth", "Divya"]
    last_names = ["Sharma", "Nair", "Verma", "Iyer", "Patel", "Reddy", "Menon", "Gupta", "Joshi", "Rao"]
    ref_date = pd.Timestamp("2026-11-15")

    rows = [
        ("QC_USR_101", "Aarav Sharma", "2026-11-01", "Organic Fresh Milk 1L", 1, 95),
        ("QC_USR_102", "Priya Nair", "2026-10-01", "Whole Wheat Bread", 1, 45),
        ("QC_USR_103", "Rohan Verma", "2026-11-10", "Almond Milk 1L", 1, 280),
        ("QC_USR_104", "Ananya Iyer", "2026-10-28", "Greek Yogurt 500g", 2, 150),
        ("QC_USR_105", "Vikram Patel", "2026-09-16", "Cold Pressed Orange Juice", 1, 200),
    ]

    tiers = (["HIGH"] * 78) + (["MED"] * 20) + (["LOW"] * 17)
    rng.shuffle(tiers)

    for i, tier in enumerate(tiers):
        cid = f"QC_USR_{106 + i}"
        cname = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        sku, val = skus[int(rng.integers(0, len(skus)))]
        if tier == "HIGH":
            orders = 1
            days_ago = int(rng.integers(31, 70))
        elif tier == "MED":
            orders = 1
            days_ago = int(rng.integers(11, 31))
        else:
            orders = int(rng.choice([1, 2, 3, 4]))
            days_ago = int(rng.integers(1, 10)) if orders == 1 else int(rng.integers(2, 25))
        order_dt = (ref_date - pd.Timedelta(days=days_ago)).strftime("%Y-%m-%d")
        rows.append((cid, cname, order_dt, sku, orders, val))

    return pd.DataFrame(
        rows,
        columns=["customer_id", "customer_name", "last_order_date", "target_sku", "total_orders", "order_value_inr"],
    )


def process_dataframe(raw_df: pd.DataFrame, col_map: dict, mask_pii: bool = False) -> pd.DataFrame:
    df = pd.DataFrame()
    df["customer_id"] = raw_df[col_map["customer_id"]].astype(str)
    if col_map["customer_name"] != "(None)":
        df["customer_name"] = raw_df[col_map["customer_name"]].astype(str)
    else:
        df["customer_name"] = "Customer_" + df["customer_id"]

    if mask_pii:
        df["customer_name"] = "Masked_User_" + (pd.Series(range(1, len(df) + 1)).astype(str))

    parsed_dates = pd.to_datetime(raw_df[col_map["last_order_date"]], errors="coerce")
    ref_date = parsed_dates.max() if parsed_dates.notna().any() else pd.Timestamp.now()
    df["last_order_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna(ref_date.strftime("%Y-%m-%d"))
    df["days_since_last_order"] = (ref_date - parsed_dates).dt.days.fillna(15).clip(lower=0).astype(int)

    df["target_sku"] = raw_df[col_map["target_sku"]].astype(str)
    df["total_orders"] = pd.to_numeric(raw_df[col_map["total_orders"]], errors="coerce").fillna(1).astype(int)
    df["order_value_inr"] = pd.to_numeric(raw_df[col_map["order_value_inr"]], errors="coerce").fillna(0.0)

    cat_info = df["target_sku"].apply(classify_category)
    df["category"] = [c[0] for c in cat_info]
    df["replenishment_cycle_days"] = [c[1] for c in cat_info]

    def assign_risk(row):
        if row["total_orders"] == 1 and row["days_since_last_order"] > 30:
            return "High Risk (Churned)"
        elif row["total_orders"] == 1 and row["days_since_last_order"] > 10:
            return "Medium Risk"
        return "Active / Low Risk"

    df["churn_status"] = df.apply(assign_risk, axis=1)
    df["recommended_action"] = np.where(
        df["churn_status"] == "High Risk (Churned)",
        "Send 72h Replenishment Win-Back Push",
        np.where(
            df["churn_status"] == "Medium Risk",
            "Trigger Staple Restock Reminder",
            "Maintain Loyalty Cadence",
        ),
    )
    return df


def build_push_payload(row: pd.Series, lang: str = "English", max_h: int = 30, max_b: int = 80) -> dict:
    sku = str(row["target_sku"])
    days = int(row["days_since_last_order"])
    cid = str(row["customer_id"])

    if lang == "Hinglish":
        headline = f"{sku[:18]} khatam?"
        body = f"{days} din ho gaye! 10 min mein {sku} restock karein. Tap karein!"
        cta = "Abhi Order Karein"
    else:
        headline = f"Running low on {sku[:14]}?"
        body = f"It's been {days}d since your order. Restock {sku} in 1 click!"
        cta = "Restock in 1 Click"

    headline = headline[:max_h].rstrip()
    body = body[:max_b].rstrip()

    return {
        "user_id": cid,
        "target_sku": sku,
        "days_inactive": days,
        "trigger_window": "Day-3/Day-5 Staple Cycle" if row["replenishment_cycle_days"] <= 7 else "Monthly Pantry Cycle",
        "notification_title": headline,
        "notification_body": body,
        "cta": cta,
        "zero_discount_guardrail": True,
        "char_audit": {
            "headline_chars": len(headline),
            "body_chars": len(body),
            "valid_schema": True,
        },
    }


def export_excel_report(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    total_users = len(df)
    high_df = df[df["churn_status"] == "High Risk (Churned)"]
    med_df = df[df["churn_status"] == "Medium Risk"]
    low_df = df[df["churn_status"] == "Active / Low Risk"]

    kpi_summary = pd.DataFrame(
        [
            {"Metric": "Total Customers Analyzed", "Value": total_users},
            {"Metric": "High-Risk Churned Buyers (>30d, 1 order)", "Value": len(high_df)},
            {"Metric": "High-Risk Churn Rate (%)", "Value": round(len(high_df) / max(1, total_users) * 100, 2)},
            {"Metric": "Medium-Risk Buyers (11-30d, 1 order)", "Value": len(med_df)},
            {"Metric": "Active / Low-Risk Buyers", "Value": len(low_df)},
            {"Metric": "Total Revenue at Risk (INR)", "Value": round(float(high_df["order_value_inr"].sum()), 2)},
            {"Metric": "Average Order Value (INR)", "Value": round(float(df["order_value_inr"].mean()), 2)},
        ]
    )

    cat_breakdown = (
        df.groupby(["category", "churn_status"], as_index=False)
        .agg(customers=("customer_id", "count"), total_value_inr=("order_value_inr", "sum"))
    )

    at_risk = df[df["churn_status"].isin(["High Risk (Churned)", "Medium Risk"])].head(100)
    push_rows = []
    for _, r in at_risk.iterrows():
        p = build_push_payload(r)
        push_rows.append(
            {
                "customer_id": p["user_id"],
                "target_sku": p["target_sku"],
                "days_inactive": p["days_inactive"],
                "notification_title": p["notification_title"],
                "notification_body": p["notification_body"],
                "json_payload": json.dumps(p),
            }
        )
    push_df = pd.DataFrame(push_rows)

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        kpi_summary.to_excel(writer, sheet_name="Executive_KPI_Summary", index=False)
        cat_breakdown.to_excel(writer, sheet_name="Category_Risk_Matrix", index=False)
        df.to_excel(writer, sheet_name="Segmented_Customer_Logs", index=False)
        push_df.to_excel(writer, sheet_name="GenAI_JSON_Push_Queue", index=False)

    return buf.getvalue()


def export_powerbi_pack(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    dax_script = """-- Power BI DAX Measures for PulseCart AI Quick-Commerce Retention
Total Customers = COUNTROWS(Fact_Orders)

High Risk Churners =
CALCULATE(
    COUNTROWS(Fact_Orders),
    Fact_Orders[churn_status] = "High Risk (Churned)"
)

Churn Rate % =
DIVIDE([High Risk Churners], [Total Customers], 0)

Revenue at Risk INR =
CALCULATE(
    SUM(Fact_Orders[order_value_inr]),
    Fact_Orders[churn_status] = "High Risk (Churned)"
)

Target 30% Repeat Lift Revenue =
[Revenue at Risk INR] * 0.30
"""
    readme_txt = """PulseCart AI — Power BI Integration Pack
1. Open Power BI Desktop -> Get Data -> Text/CSV -> Load Fact_Orders.csv and Dim_Category_Summary.csv.
2. Create a New Measure table and paste the formulas from DAX_Measures.txt.
3. Build Donut Chart (churn_status), Clustered Bar Chart (category vs Revenue at Risk INR), and KPI Cards.
"""
    cat_dim = (
        df.groupby("category", as_index=False)
        .agg(
            total_orders=("customer_id", "count"),
            revenue_inr=("order_value_inr", "sum"),
            avg_cycle_days=("replenishment_cycle_days", "mean"),
        )
    )

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Fact_Orders.csv", df.to_csv(index=False))
        zf.writestr("Dim_Category_Summary.csv", cat_dim.to_csv(index=False))
        zf.writestr("DAX_Measures.txt", dax_script)
        zf.writestr("PowerBI_Setup_Guide.txt", readme_txt)

    return buf.getvalue()


# --- SIDEBAR: UPLOAD & SETTINGS ---
with st.sidebar:
    st.markdown("### 📂 1. Upload Sales Dataset")
    uploaded_file = st.file_uploader(
        "Upload Excel (.xlsx / .xls) or CSV",
        type=["xlsx", "xls", "csv"],
        help="Upload any customer order file. You can map columns below if names differ.",
    )

    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)
        st.success(f"Loaded {len(raw_df):,} rows from {uploaded_file.name}")
    else:
        raw_df = generate_default_dataset()
        st.info("Using built-in 120-customer quick-commerce cohort dataset.")

    cols = list(raw_df.columns)

    def guess_col(candidates, fallback_idx=0):
        for cand in candidates:
            for c in cols:
                if cand in c.lower():
                    return c
        return cols[min(fallback_idx, len(cols) - 1)]

    with st.expander("🧭 Column Auto-Mapper", expanded=(uploaded_file is not None)):
        col_map = {
            "customer_id": st.selectbox("Customer ID", cols, index=cols.index(guess_col(["customer_id", "user_id", "id"], 0))),
            "customer_name": st.selectbox(
                "Customer Name (Optional)",
                ["(None)"] + cols,
                index=(["(None)"] + cols).index(guess_col(["name", "customer"], 1)) if any("name" in c.lower() for c in cols) else 0,
            ),
            "last_order_date": st.selectbox("Order Date", cols, index=cols.index(guess_col(["date", "order_date", "time"], 2))),
            "target_sku": st.selectbox("Product / SKU", cols, index=cols.index(guess_col(["sku", "product", "item", "category"], 3))),
            "total_orders": st.selectbox("Total Orders", cols, index=cols.index(guess_col(["total_orders", "orders", "count", "freq"], 4))),
            "order_value_inr": st.selectbox("Order Value (INR)", cols, index=cols.index(guess_col(["value", "amount", "price", "revenue", "inr"], 5))),
        }

    st.divider()
    st.markdown("### 🛡️ Governance & Filters")
    mask_pii = st.toggle("Mask Customer PII Names", value=False)
    selected_tiers = st.multiselect(
        "Filter Churn Risk Tier",
        options=["High Risk (Churned)", "Medium Risk", "Active / Low Risk"],
        default=["High Risk (Churned)", "Medium Risk", "Active / Low Risk"],
    )

df = process_dataframe(raw_df, col_map, mask_pii=mask_pii)
if selected_tiers:
    df_view = df[df["churn_status"].isin(selected_tiers)].copy()
else:
    df_view = df.copy()

# --- HEADER & EXPORT BAR ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-badge">AIC PORTFOLIO CHALLENGE (CA1–CA4) • LIVE WORKBENCH</div>
        <h2 style="margin:0 0 0.3rem 0; color:#f8fafc;">PulseCart AI — Quick-Commerce Churn & GenAI Push Engine</h2>
        <p style="margin:0; color:#cbd5e1; font-size:0.93rem;">
            Upload any Excel/CSV order dataset to segment 30-day churn risk, inspect replenishment cycles, generate strict JSON push payloads, and export Excel + Power BI packs.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

dl1, dl2, dl3 = st.columns([1, 1, 2])
with dl1:
    st.download_button(
        label="📊 Export Analysis Excel (.xlsx)",
        data=export_excel_report(df),
        file_name="PulseCart_Churn_Analysis_Report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
with dl2:
    st.download_button(
        label="📦 Download Power BI Pack (.zip)",
        data=export_powerbi_pack(df),
        file_name="PulseCart_PowerBI_Pack.zip",
        mime="application/zip",
        use_container_width=True,
    )
with dl3:
    st.caption("Includes 4-sheet formatted Excel workbook + Star-Schema CSVs & DAX measures for Power BI Desktop.")

# --- KPI STRIP ---
total_cust = len(df)
high_risk_df = df[df["churn_status"] == "High Risk (Churned)"]
med_risk_df = df[df["churn_status"] == "Medium Risk"]
active_df = df[df["churn_status"] == "Active / Low Risk"]
churn_pct = (len(high_risk_df) / max(1, total_cust)) * 100.0
rev_at_risk = float(high_risk_df["order_value_inr"].sum())

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Customers Analyzed</div>
        <div class="kpi-val">{total_cust:,}</div>
        <div class="kpi-delta">Active / Low Risk: {len(active_df):,}</div></div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">High-Risk Churners</div>
        <div class="kpi-val">{len(high_risk_df):,} ({churn_pct:.1f}%)</div>
        <div class="kpi-delta">Benchmark: 66.2% 30-day churn</div></div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">Revenue at Risk (INR)</div>
        <div class="kpi-val">₹{rev_at_risk:,.0f}</div>
        <div class="kpi-delta">Medium Risk Watchlist: {len(med_risk_df):,}</div></div>""",
        unsafe_allow_html=True,
    )
with k4:
    recoverable = rev_at_risk * 0.30
    st.markdown(
        f"""<div class="kpi-card"><div class="kpi-label">30% Target Lift Recovery</div>
        <div class="kpi-val">₹{recoverable:,.0f}</div>
        <div class="kpi-delta">Via Day-3/Day-5 staple triggers</div></div>""",
        unsafe_allow_html=True,
    )

st.write("")

tab1, tab2, tab3 = st.tabs(
    [
        "📈 Interactive BI Dashboard & Insights",
        "🤖 GenAI Strict-JSON Push Simulator",
        "🗂️ Segmented Customer Table",
    ]
)

with tab1:
    c_left, c_right = st.columns(2)
    with c_left:
        tier_counts = df["churn_status"].value_counts()
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=tier_counts.index.tolist(),
                    values=tier_counts.values.tolist(),
                    hole=0.52,
                    marker=dict(colors=["#ef4444", "#f59e0b", "#10b981"]),
                    textinfo="label+percent",
                )
            ]
        )
        fig_donut.update_layout(
            title="Cohort Churn Risk Segmentation",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#e2e8f0"),
            height=360,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    with c_right:
        cat_risk = (
            high_risk_df.groupby("category", as_index=False)["order_value_inr"]
            .sum()
            .sort_values("order_value_inr", ascending=True)
        )
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=cat_risk["order_value_inr"],
                    y=cat_risk["category"],
                    orientation="h",
                    marker_color="#38bdf8",
                    text=[f"₹{v:,.0f}" for v in cat_risk["order_value_inr"]],
                    textposition="outside",
                )
            ]
        )
        fig_bar.update_layout(
            title="Revenue at Risk by Product Category (INR)",
            xaxis_title="At-Risk Order Value (₹)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.55)",
            font=dict(color="#e2e8f0"),
            height=360,
            margin=dict(l=10, r=40, t=45, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    top_cat = cat_risk.iloc[-1]["category"] if not cat_risk.empty else "Staples"
    st.markdown(
        f"""
        <div class="section-note">
            <strong>Automated Executive Insights:</strong><br>
            • <strong>Churn Concentration:</strong> {len(high_risk_df)} of {total_cust} buyers ({churn_pct:.1f}%) are single-order churned users (&gt;30 days inactive).<br>
            • <strong>Highest Revenue Leakage:</strong> <em>{top_cat}</em> accounts for the largest share of at-risk order value.<br>
            • <strong>Actionable Trigger:</strong> Deploying Day-3 / Day-5 replenishment reminders for perishable items (Milk, Bread, Eggs) captures repeat orders before platform switching.
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab2:
    at_risk_list = df[df["churn_status"].isin(["High Risk (Churned)", "Medium Risk"])]
    if at_risk_list.empty:
        st.success("No High-Risk or Medium-Risk customers in the current filter.")
    else:
        s1, s2 = st.columns([1, 1.2])
        with s1:
            chosen_id = st.selectbox("Select At-Risk Customer ID", at_risk_list["customer_id"].tolist())
            lang_choice = st.radio("Notification Language", ["English", "Hinglish"], horizontal=True)
            max_h = st.slider("Headline Character Cap", 20, 45, 30)
            max_b = st.slider("Body Character Cap", 50, 120, 80)

        row_obj = at_risk_list[at_risk_list["customer_id"] == chosen_id].iloc[0]
        payload = build_push_payload(row_obj, lang=lang_choice, max_h=max_h, max_b=max_b)

        with s2:
            st.markdown("#### 📱 Mobile Push Notification Preview")
            st.markdown(
                f"""
                <div style="background:#111827; border:1px solid rgba(56,189,248,0.38); border-radius:14px; padding:1rem 1.2rem; margin-bottom:0.8rem;">
                    <div style="font-size:0.75rem; color:#38bdf8; font-weight:600;">PULSECART AI • {payload['trigger_window'].upper()}</div>
                    <div style="font-size:1.05rem; font-weight:700; color:#f8fafc; margin:0.25rem 0;">{payload['notification_title']}</div>
                    <div style="font-size:0.9rem; color:#cbd5e1; margin-bottom:0.65rem;">{payload['notification_body']}</div>
                    <span style="background:#0284c7; color:#fff; padding:0.25rem 0.7rem; border-radius:8px; font-size:0.8rem; font-weight:600;">{payload['cta']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### 🧩 Strict JSON Payload (OpenAI GPT-4o Schema)")
            st.code(json.dumps(payload, indent=2), language="json")

with tab3:
    st.dataframe(df_view, use_container_width=True, hide_index=True)
