import streamlit as st
st.set_page_config(page_title="Fraud Detection", layout="wide")


import json
import os
import uuid
import asyncio
import tempfile
import re
from typing import List, Dict, Any, Optional
from st_audiorec import st_audiorec
from dotenv import load_dotenv
import google.generativeai as genai
import mimetypes

# ---- local imports -------------------------------------------------
from internet_fraud_detection.agent import call_agent_async
# ------------------------------------------------------------------ #

# Config & DB paths
# (No changes)
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRANSACTION_DB = os.path.join(BASE_DIR, "transactions_db.json")
FRAUD_DB = os.path.join(BASE_DIR, "fraud_results_db.json")

# ------------------------------------------------------------------ #
# JSON helpers (No changes)
# ------------------------------------------------------------------ #
def clean_json_block(text: str) -> str:
    if not isinstance(text, str):
        return text
    # This regex handles '```json' and '```' markers
    return re.sub(r"^\s*```(?:json)?\s*|```?\s*$", "", text, flags=re.IGNORECASE).strip()


def is_valid_transaction(obj: Any) -> bool:
    return isinstance(obj, dict) and bool(obj)


def load_json_db(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        backup = path + ".bak"
        if os.path.exists(backup):
            try:
                with open(backup, "r", encoding="utf-8") as f:
                    data = json.load(f)
                save_json_db(path, data)
                return data
            except Exception:
                pass
        return []


def save_json_db(path: str, data: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", dir=os.path.dirname(path)) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp_path = tmp.name
    if os.path.exists(path):
        try:
            os.replace(path, path + ".bak")
        except Exception:
            pass
    os.replace(tmp_path, path)


# ------------------------------------------------------------------ #
# File processing (No changes)
# ------------------------------------------------------------------ #

def process_all_inputs_at_once(
    uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile],
    recorded_audio_bytes: bytes | None,
    typed_text: str | None,
    model_name: str = "gemini-2.5-flash-lite" # Using 1.5-flash as 2.5 is not public
) -> str:
    """
    Sends all provided documents (PDF, image, audio, text) to Gemini
    in a single request and asks for a consolidated JSON output.
    """

    # This prompt is a combination of your 'extract' and 'combine' prompts.
    # It instructs the model to do *both* steps at once.
    prompt = """
You are an expert financial document processing assistant. Analyze all the following source documents (which are marked with '--- SOURCE: ... ---') and text. Extract, consolidate, deduplicate, and normalize all information.

Produce JSON and nothing else.

Rules:

1.  **Output valid JSON only** (no explanations, no "```json" markers).
2.  If all sources describe the *same* document, return a **single JSON object**.
3.  If they describe *multiple separate* financial documents, return a **JSON array of objects**.
4.  For each document object, include these top-level fields (use `null` where absent):
    * `document_type`: (e.g., "invoice", "receipt", "statement")
    * `document_date`: "YYYY-MM-DD"
    * `issue_date`: "YYYY-MM-DD"
    * `due_date`: "YYYY-MM-DD"
    * `currency`: (e.g., "USD", "EUR")
    * `vendor`: { "name": "...", "address": "...", "contact": "...", "tax_id": "..." }
    * `customer`: { "name": "...", "address": "...", "account_id": "..." }
    * `invoice_number`: "..."
    * `purchase_order_number`: "..."
    * `transaction_ids`: []
    * `category`: (Context-derived, e.g., "subscription", "dining", "supplies")
    * `summary`: "Brief summary of the Financial Record. with key details like vendor name, amount, date and more."
    * `line_items`: [
        {
          "description": "...",
          "quantity": 1.0,
          "unit_price": 100.0,
          "line_total": 100.0,
          "tax_rate": null,
          "tax_amount": 5.0,
          "discount": 0.0,
          "sources": ["UPLOADED_PDF"]
        }
      ]
    * `subtotal`: 100.0
    * `total_tax`: 5.0
    * `total_fees`: 0.0
    * `amount_due`: 105.0
    * `amount_paid`: 0.0
    * `outstanding_balance`: 105.0
    * `context`: "Brief reason/purpose for the transaction."
    * `sources`: An object mapping *each field name* to an array of source tags.
        * **Example**: { "invoice_number": ["UPLOADED_PDF", "UPLOADED_IMAGE"], "amount_due": ["RECORDED_AUDIO"] }
    * `confidence`: A 0.0–1.0 score for the accuracy of this consolidated object.
    * `notes`: "Explain any ambiguities or grouping uncertainties here."

5.  **Use these exact source tags for attribution:**
    * "UPLOADED_PDF"
    * "UPLOADED_IMAGE"
    * "UPLOADED_AUDIO"
    * "RECORDED_AUDIO"
    * "TYPED_TEXT"
    (Base the tag on the '--- SOURCE: ... ---' marker for each document.)

6.  Normalize all numeric fields to numbers (no currency symbols).
7.  Do not invent values.

After applying all rules, return only the JSON result.
"""

    contents_list = [prompt]

    # 1. Add uploaded files
    if uploaded_files:
        for f in uploaded_files:
            file_bytes = f.getvalue()
            # Use mimetypes library for broader support, fallback to st.type
            mime_type = mimetypes.guess_type(f.name)[0] or f.type
            
            if mime_type.startswith("image/"):
                tag = "--- SOURCE: UPLOADED_IMAGE ---"
                blob = {"mime_type": mime_type, "data": file_bytes}
            elif mime_type == "application/pdf":
                tag = "--- SOURCE: UPLOADED_PDF ---"
                blob = {"mime_type": mime_type, "data": file_bytes}
            elif mime_type.startswith("audio/"):
                tag = "--- SOURCE: UPLOADED_AUDIO ---"
                blob = {"mime_type": mime_type, "data": file_bytes}
            elif mime_type == "text/plain":
                contents_list.append("--- SOURCE: TYPED_TEXT ---")
                contents_list.append(file_bytes.decode('utf-8'))
                continue  # Skip blob part
            else:
                st.warning(f"Skipping unsupported file type: {f.name} ({mime_type})")
                continue  # Skip unsupported
            
            contents_list.append(tag)
            contents_list.append(blob)

    # 2. Add recorded audio
    if recorded_audio_bytes:
        contents_list.append("--- SOURCE: RECORDED_AUDIO ---")
        contents_list.append({"mime_type": "audio/wav", "data": recorded_audio_bytes})

    # 3. Add typed text
    if typed_text and typed_text.strip():
        contents_list.append("--- SOURCE: TYPED_TEXT ---")
        contents_list.append(typed_text)

    if len(contents_list) == 1:  # Only prompt, no data
        return '{"error":"no input text provided","data":null}'

    # Call the model
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(contents_list)
        return response.text
    except Exception as e:
        st.error(f"Error calling Generative AI: {e}")
        return f'{{"error":"API call failed: {str(e)}" }}'


def show_preview(file): # (No changes)
    if file.type.startswith("image/"):
        st.image(file, width=200)
    elif file.type.startswith("audio/"):
        st.audio(file)
    elif file.type == "application/pdf":
        st.write(f"PDF: {file.name}")
    elif file.type == "text/plain":
        preview = file.getvalue().decode("utf-8")[:500]
        st.text_area("Preview", preview + ("..." if len(preview) == 500 else ""), height=100,
                     label_visibility="collapsed")
    else:
        st.write(file.name)


# ------------------------------------------------------------------ #
# Async fraud analysis (FIX: RE-ADDED THIS FUNCTION)
# ------------------------------------------------------------------ #
async def run_fraud_analysis(txs: List[Dict]) -> List[Dict]:
    """
    Iterates over a list of transaction dicts, converts each to a JSON string,
    and calls the fraud detection agent for each one.
    """
    results = []
    for tx in txs:
        try:
            # 'id' should have been added in main(), but good to double-check
            if "id" not in tx:
                 tx["id"] = str(uuid.uuid4())
            
            await asyncio.sleep(2)  # gentle rate-limit
            
            # Convert the single transaction dict to a JSON string
            tx_string = json.dumps(tx, ensure_ascii=False)
            
            # Call the agent with the JSON string
            resp = await call_agent_async(tx_string)
            
            cleaned = clean_json_block(resp or "")
            try:
                fraud = json.loads(cleaned)
            except json.JSONDecodeError:
                fraud = {"raw_response": cleaned, "error": "invalid_json_response_from_agent"}
                
            fraud["transaction_id"] = tx["id"]
            results.append(fraud)
        except Exception as e:
            results.append({"transaction_id": tx.get("id"), "error": str(e)})
    return results


# ------------------------------------------------------------------ #
# Main app
# ------------------------------------------------------------------ #
def main():
    st.set_page_config(page_title="Fraud Detection", layout="wide")
    load_dotenv()
    
    # --- CONFIGURE GENERATIVE AI ---
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    except Exception as e:
        st.error(f"Error configuring Google AI. Is GEMINI_API_KEY set? {e}")
        st.stop()
    # -------------------------------

    # Load DBs
    global transactions, fraud_results
    transactions = load_json_db(TRANSACTION_DB)
    fraud_results = load_json_db(FRAUD_DB)

    # ------------------- Sidebar -------------------
    # (No changes)
    with st.sidebar:
        st.header("Database")
        if st.button("Clear All", type="secondary"):
            transactions.clear()
            fraud_results.clear()
            save_json_db(TRANSACTION_DB, transactions)
            save_json_db(FRAUD_DB, fraud_results)
            st.success("Cleared.")
            st.rerun()
        # ... (rest of sidebar code is unchanged) ...
        if st.button("Reload from Disk"):
            transactions = load_json_db(TRANSACTION_DB)
            fraud_results = load_json_db(FRAUD_DB)
            st.success("Reloaded.")
            st.rerun()

        st.divider()
        st.download_button(
            "Download Transactions",
            data=json.dumps(transactions, indent=2, ensure_ascii=False),
            file_name="transactions_db.json",
            mime="application/json",
        )
        st.download_button(
            "Download Fraud Results",
            data=json.dumps(fraud_results, indent=2, ensure_ascii=False),
            file_name="fraud_results_db.json",
            mime="application/json",
        )
        st.divider()
        search = st.text_input("Search Transactions", placeholder="keyword...")

    # ------------------- Input columns -------------------
    # (No changes)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input")
        uploaded = st.file_uploader(
            "Upload Files",
            type=["png", "jpg", "jpeg", "mp3", "wav", "m4a", "pdf", "txt"],
            accept_multiple_files=True,
            help="Images, audio, PDFs, plain text",
        )
        audio_bytes = st_audiorec()
        user_text = st.text_area("Paste / type text", height=150, placeholder="transaction details…")

    with col2:
        st.subheader("Preview")
        if uploaded:
            for f in uploaded:
                with st.expander(f.name, expanded=False):
                    show_preview(f)
        if audio_bytes:
            st.audio(audio_bytes, format="audio/wav")
        if user_text.strip():
            st.text(user_text[:300] + ("..." if len(user_text) > 300 else ""))

    # ------------------- Submit (OPTIMIZED) -------------------
    if st.button("Submit & Analyze", type="primary", use_container_width=True):
        if not (uploaded or audio_bytes or user_text.strip()):
            st.error("Provide at least one input.")
            st.stop()

        # This one block replaces all the old extraction logic
        with st.spinner("Analyzing all documents at once..."):
            consolidated = process_all_inputs_at_once(
                uploaded_files=uploaded,
                recorded_audio_bytes=audio_bytes,
                typed_text=user_text.strip() if user_text else None
            )
            cleaned = clean_json_block(consolidated)
        
        # This 'parse & store' logic is the same as your original
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                parsed = [parsed]  # Ensure it's a list for processing

            valid_txs = []
            for doc in parsed:
                if not is_valid_transaction(doc):
                    continue
                # Ensure a unique ID for the fraud analysis step
                doc["id"] = doc.get("id", str(uuid.uuid4()))
                valid_txs.append(doc)

            if not valid_txs:
                st.error("No valid transaction JSON found after extraction.")
                st.code(cleaned, language="json")
            else:
                transactions.extend(valid_txs)
                save_json_db(TRANSACTION_DB, transactions)

                # This fraud analysis step is unchanged
                with st.spinner(f"Running fraud analysis on {len(valid_txs)} transaction(s)…"):
                    
                    # --- THIS IS THE FIX ---
                    # Call the helper function that iterates and calls the agent
                    fraud_out = asyncio.run(run_fraud_analysis(valid_txs))
                    # -----------------------
                    
                    fraud_results.extend(fraud_out)
                    save_json_db(FRAUD_DB, fraud_results)

                st.success(f"Stored {len(valid_txs)} transaction(s) + fraud results.")
                st.subheader("New Fraud Analysis Results")
                st.json(fraud_out, expanded=True)

        except json.JSONDecodeError as e:
            st.error("Consolidation JSON was invalid and could not be parsed.")
            with st.expander("Raw Model Output"):
                st.code(cleaned, language="json")
            st.write(f"JSON Error: {e}")
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
            st.code(cleaned, language="json")


    # ------------------- DB view -------------------
    # (No changes)
    st.divider()
    st.subheader("Stored Transactions")
    if search:
        filtered = [
            t for t in transactions
            if search.lower() in json.dumps(t, ensure_ascii=False).lower()
        ]
        st.write(f"**{len(filtered)}** matches:")
        st.json(filtered)
    else:
        st.write(f"**{len(transactions)}** total")
        if transactions:
            st.json(transactions[-10:], expanded=False) # Show last 10, collapsed

    st.subheader("Fraud Analysis Results")
    st.write(f"**{len(fraud_results)}** total")
    if fraud_results:
        st.json(fraud_results[-10:], expanded=False) # Show last 10, collapsed


if __name__ == "__main__":
    main()