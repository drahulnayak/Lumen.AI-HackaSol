import json
import os
import uuid
import asyncio
import tempfile
import mimetypes
import re
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
import google.generativeai as genai

# ---- local imports -------------------------------------------------
from internet_fraud_detection.agent import call_agent_async
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
# CONFIG & DB PATHS
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRANSACTION_DB = os.path.join(BASE_DIR, "transactions_db.json")
FRAUD_DB = os.path.join(BASE_DIR, "fraud_results_db.json")

# ------------------------------------------------------------------ #
# JSON HELPERS
# ------------------------------------------------------------------ #
def clean_json_block(text: str) -> str:
    if not isinstance(text, str):
        return text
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
    with tempfile.NamedTemporaryFile("w", delete=False,
                                     encoding="utf-8",
                                     dir=os.path.dirname(path)) as tmp:
        json.dump(data, tmp, indent=2, ensure_ascii=False)
        tmp_path = tmp.name
    if os.path.exists(path):
        try:
            os.replace(path, path + ".bak")
        except Exception:
            pass
    os.replace(tmp_path, path)

# ------------------------------------------------------------------ #
# EXTRACTION CORE
# ------------------------------------------------------------------ #
def process_all_inputs_at_once(
    uploaded_files: List,
    recorded_audio_bytes: bytes | None,
    typed_text: str | None,
    model_name: str = "gemini-2.5-flash-lite"
) -> str:
    prompt = """You are an expert financial document processing assistant. Analyze all the following source documents (which are marked with '--- SOURCE: ... ---') and text. Extract, consolidate, deduplicate, and normalize all information.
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
8.  If no relevant information is found, return an empty JSON object: `{}`.
After applying all rules, return only the JSON result."""

    contents_list = [prompt]

    # Uploaded files
    for f in uploaded_files or []:
        file_bytes = f.getvalue()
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
            contents_list.append(file_bytes.decode("utf-8"))
            continue
        else:
            continue
        contents_list.append(tag)
        contents_list.append(blob)

    # Recorded audio
    if recorded_audio_bytes:
        contents_list.append("--- SOURCE: RECORDED_AUDIO ---")
        contents_list.append({"mime_type": "audio/wav", "data": recorded_audio_bytes})

    # Typed text
    if typed_text and typed_text.strip():
        contents_list.append("--- SOURCE: TYPED_TEXT ---")
        contents_list.append(typed_text)

    if len(contents_list) == 1:
        return 'no inputs provided'

    try:
        model = genai.GenerativeModel(model_name)
        resp = model.generate_content(contents_list)
        return resp.text
    except Exception as e:
        return json.dumps({"error": f"API call failed: {str(e)}"})

# ------------------------------------------------------------------ #
# ASYNC FRAUD ANALYSIS
# ------------------------------------------------------------------ #
async def run_fraud_analysis(txs: List[Dict]) -> List[Dict]:
    results = []
    for tx in txs:
        try:
            if "id" not in tx:
                tx["id"] = str(uuid.uuid4())
            await asyncio.sleep(2)
            json_str = json.dumps(tx, ensure_ascii=False)
            resp = await call_agent_async(json_str)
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
# INITIALIZATION (CONFIG GEMINI)
# ------------------------------------------------------------------ #
def main():
    load_dotenv()
    try:
        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    except Exception as e:
        print("GenAI configuration error:", e)
        return None

main()  # run config on load

# ------------------------------------------------------------------ #
# FASTAPI ENDPOINT (ALL IN SAME FILE)
# ------------------------------------------------------------------ #
app = FastAPI(title="Fraud Extraction API")

@app.post("/process_fastapi")
async def process_fastapi(
    files: Optional[List[UploadFile]] = File(None),
    typed_text: str = Form(""),
):
    """
    Single API endpoint:
    - Accept files + text
    - Extract transactions
    - Save to DB
    - Run fraud detection
    - Save fraud results
    - Return both
    """
    # Convert FastAPI uploads → pseudo Streamlit objects
    converted_files = []
    if files:
        for f in files:
            data = await f.read()
            converted_files.append(
                type(
                    "FakeUpload",
                    (),
                    {
                        "name": f.filename,
                        "type": f.content_type,
                        "getvalue": lambda b=data: b
                    }
                )
            )
    print(typed_text)

    # Extraction step
    raw = process_all_inputs_at_once(
        uploaded_files=converted_files,
        recorded_audio_bytes=None,
        typed_text=typed_text
    )
    if raw == 'no inputs provided':
        return JSONResponse(
            status_code=400,
            content={"error": "no_inputs_provided"}
        )
    cleaned = clean_json_block(raw)
    if cleaned == '{}':
        return {"extracted": [], "fraud_results": []}
    try:
        extracted = json.loads(cleaned)
    except json.JSONDecodeError:
        return JSONResponse(
            status_code=422,
            content={"error": "invalid_json_in_extraction", "raw_response": cleaned}
        )

    tx_list = extracted if isinstance(extracted, list) else [extracted]

    # Load DBs
    tx_db = load_json_db(TRANSACTION_DB)
    fraud_db = load_json_db(FRAUD_DB)
    fraud_results = []

    # Process transactions
    for tx in tx_list:
        if is_valid_transaction(tx):
            if "id" not in tx:
                tx["id"] = str(uuid.uuid4())
            tx_db.append(tx)
            # Fraud analysis
            fr = await run_fraud_analysis([tx])
            fraud_results.extend(fr)
            for r in fr:
                fraud_db.append(r)

    # Save DBs
    save_json_db(TRANSACTION_DB, tx_db)
    save_json_db(FRAUD_DB, fraud_db)

    return {"extracted": tx_list, "fraud_results": fraud_results}

# ------------------------------------------------------------------ #
# RUNNING DIRECTLY
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)