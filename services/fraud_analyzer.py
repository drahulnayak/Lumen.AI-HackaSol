import json
import uuid
import asyncio
from internet_fraud_detection.agent import call_agent_async
from services.extractor import clean_json_block

async def run_fraud_analysis(txs):
    results = []

    for tx in txs:
        try:
            if "id" not in tx:
                tx["id"] = str(uuid.uuid4())

            # Rate-limit between calls
            await asyncio.sleep(2)

            tx_string = json.dumps(tx, ensure_ascii=False)
            resp = await call_agent_async(tx_string)

            cleaned = clean_json_block(resp or "")
            try:
                fraud = json.loads(cleaned)
            except:
                fraud = {"raw_response": cleaned, "error": "invalid_json"}

            fraud["transaction_id"] = tx["id"]
            results.append(fraud)

        except Exception as e:
            results.append({"transaction_id": tx.get("id"), "error": str(e)})

    return results
