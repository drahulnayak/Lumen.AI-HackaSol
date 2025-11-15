import streamlit as st
import json
import uuid
import os
from dotenv import load_dotenv
import google.generativeai as genai
from collections import defaultdict
from datetime import datetime
import pandas as pd
import re

# ---- Shared helpers -------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRANSACTION_DB = os.path.join(os.path.dirname(BASE_DIR), "transactions_db.json")

def load_json_db(path: str):
    if not os.path.exists(path):
        st.error(f"Database file not found at: {path}")
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception as e:
        st.error(f"Error loading {path}: {e}")
        return []

# ---------------------------------------------------------------------
# CRASH-PROOF HELPERS
# ---------------------------------------------------------------------

def normalize_category(val):
    if isinstance(val, str) and val.strip():
        return val.strip()
    return "uncategorized"

def safe_amount(tx):
    for k in ("amount_due", "amount_paid"):
        v = tx.get(k)
        try:
            if v is not None:
                return float(v)
        except:
            continue
    return 0.0

def safe_vendor_name(v):
    if isinstance(v, dict) and isinstance(v.get("name"), str):
        return v["name"]
    return "Unknown"

def safe_date_string(d):
    try:
        return datetime.fromisoformat(d)
    except:
        return None

# ---------------------------------------------------------------------
# CRASH-PROOF GLOBAL INSIGHTS
# ---------------------------------------------------------------------

def compute_global_insights(transactions):
    results = {
        "total_spend": 0,
        "avg_transaction": 0,
        "max_spend_transaction": 0,
        "min_spend_transaction": 0,
        "category_totals": {},
        "vendor_totals": {},
        "missing_field_counts": {},
        "num_transactions": len(transactions),
        "earliest_date": None,
        "latest_date": None,
    }

    if not transactions:
        return results

    totals = []
    category_totals = defaultdict(float)
    vendor_totals = defaultdict(float)
    missing_fields = defaultdict(int)
    date_values = []

    for tx in transactions:
        try:
            amount = safe_amount(tx)
            vendor = safe_vendor_name(tx.get("vendor"))
            category = normalize_category(tx.get("category"))

            totals.append(amount)
            category_totals[category] += amount
            vendor_totals[vendor] += amount

            d = safe_date_string(tx.get("document_date"))
            if d:
                date_values.append(d)

            for key, value in tx.items():
                if value in (None, "", [], {}, "null"):
                    missing_fields[key] += 1

        except Exception:
            continue  # skip any corrupted row

    # Safe aggregation
    try:
        results["total_spend"] = sum(totals)
        results["avg_transaction"] = (sum(totals) / len(totals)) if totals else 0
        results["max_spend_transaction"] = max(totals) if totals else 0
        results["min_spend_transaction"] = min(totals) if totals else 0
        results["category_totals"] = dict(category_totals)
        results["vendor_totals"] = dict(vendor_totals)
    except:
        pass

    try:
        results["earliest_date"] = (
            min(date_values).isoformat() if date_values else None
        )
        results["latest_date"] = (
            max(date_values).isoformat() if date_values else None
        )
    except:
        pass

    try:
        results["missing_field_counts"] = dict(missing_fields)
    except:
        pass

    return results

# ---------------------------------------------------------------------
# MAIN STREAMLIT APP
# ---------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Insights", layout="wide")

    load_dotenv()
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        st.error("Gemini API key missing. Set GEMINI_API_KEY environment variable.")
        st.stop()

    try:
        genai.configure(api_key=key)
    except Exception as e:
        st.error(f"Failed to configure Gemini: {e}")
        st.stop()

    st.title("📊 Global & Category Insights")

    transactions = load_json_db(TRANSACTION_DB)
    if not transactions:
        st.info("No transactions available yet.")
        return

    # ==============================================================  
    # GLOBAL METRICS  
    # ==============================================================  
    st.subheader("🔎 Global Logical Insights")

    global_data = compute_global_insights(transactions)

    colA, colB, colC, colD = st.columns(4)
    colA.metric("Total Spend", f"${global_data['total_spend']:,.2f}")
    colB.metric("Average Transaction", f"${global_data['avg_transaction']:,.2f}")
    colC.metric("Highest Transaction", f"${global_data['max_spend_transaction']:,.2f}")
    colD.metric("Lowest Transaction", f"${global_data['min_spend_transaction']:,.2f}")

    # CATEGORY SPEND BAR CHART
    col1, col2 = st.columns(2)
    with col1:
        st.write("#### Global Spending by Category")
        cat_totals = global_data["category_totals"]
        if cat_totals:
            cat_df = pd.DataFrame(cat_totals.items(), columns=["Category", "Total Spend"]).sort_values("Total Spend", ascending=False)
            st.bar_chart(cat_df.set_index("Category"))
        else:
            st.info("No category data to display.")

    # VENDOR SPEND BAR CHART
    with col2:
        st.write("#### Top 15 Global Vendors by Spend")
        ven_totals = global_data["vendor_totals"]
        if ven_totals:
            ven_df = pd.DataFrame(ven_totals.items(), columns=["Vendor", "Total Spend"]).sort_values("Total Spend", ascending=False)
            st.bar_chart(ven_df.head(15).set_index("Vendor"))
        else:
            st.info("No vendor data to display.")

    with st.expander("Global Missing Data Analysis (Raw)"):
        st.json(global_data["missing_field_counts"])

    # ==============================================================  
    # CATEGORY DEEP-DIVE  
    # ==============================================================  
    st.divider()
    st.subheader("🎯 Category Deep-Dive Insights")

    categories = sorted({normalize_category(tx.get("category")) for tx in transactions})
    selected_category = st.selectbox("Select category", categories)

    filtered = []
    for tx in transactions:
        try:
            if normalize_category(tx.get("category")) == selected_category:
                filtered.append({
                    "id": tx.get("id"),
                    "category": selected_category,
                    "summary": tx.get("summary"),
                    "amount_due": tx.get("amount_due"),
                    "amount_paid": tx.get("amount_paid"),
                    "vendor": safe_vendor_name(tx.get("vendor")),
                    "document_date": tx.get("document_date"),
                })
        except:
            continue

    filtered = sorted(
        filtered,
        key=lambda x: safe_amount(x),
        reverse=True
    )

    st.write(f"Found **{len(filtered)}** transactions for '{selected_category}'")

    # CATEGORY TOP VENDORS
    if filtered:
        st.write(f"#### Top 15 Vendors in '{selected_category}'")

        category_vendor_totals = defaultdict(float)
        for tx in filtered:
            try:
                category_vendor_totals[tx.get("vendor")] += safe_amount(tx)
            except:
                continue

        if category_vendor_totals:
            cat_ven_df = pd.DataFrame(
                category_vendor_totals.items(),
                columns=["Vendor", "Total Spend"]
            ).sort_values("Total Spend", ascending=False)
            st.bar_chart(cat_ven_df.head(15).set_index("Vendor"))
        else:
            st.info(f"No vendor spending data to graph for '{selected_category}'.")

    with st.expander(f"View all {len(filtered)} transactions (sorted by amount)"):
        st.json(filtered)

    # ==============================================================  
    # GEMINI INSIGHTS  
    # ==============================================================  

    if st.button(f"Generate Qualitative Insights for '{selected_category}'", type="primary"):
        with st.spinner("Generating via Gemini..."):

            prompt = f"""
You are a financial analyst. Analyze the following category and global spending data and produce a clear markdown report.

=========================
GLOBAL INSIGHTS
=========================
{json.dumps(global_data, indent=2)}

=========================
CATEGORY: {selected_category}
TRANSACTIONS
=========================
{json.dumps(filtered, indent=2, ensure_ascii=False)}

Produce:
1. Executive summary
2. Top vendors
3. Anomalies & outliers
4. Actionable recommendations
"""

            try:
                model = genai.GenerativeModel("gemini-2.5-flash-lite")
                response = model.generate_content(prompt)

                st.subheader(f"📈 AI-Generated Insights for '{selected_category}'")
                st.markdown(response.text)

                with st.expander("View raw AI text response"):
                    st.text(response.text)

            except Exception as e:
                st.error(f"Error generating insights: {e}")

if __name__ == "__main__":
    main()
