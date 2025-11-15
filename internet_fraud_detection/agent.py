from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types
import asyncio
from dotenv import load_dotenv
import os
load_dotenv()

os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

root_agent = Agent(
    name="fraud_analyst_agent",
    model="gemini-2.0-flash",  # or gemini-1.5-pro, etc.
    description="Analyzes financial records for fraud using Google Search.",
    instruction="""
You are an expert fraud analyst. Analyze the provided UnifiedFinancialRecord for fraud.

1. Extract the record_id.
2. Identify the main external entity: actor.vendor or actor.payee.
3. If found, use the `search_google` tool to check for scam/fraud reports.
4. Check internal red flags: large amount (> $10,000), vague items ("consulting", "fee"), old dates.
5. Assign risk: HIGH (external fraud evidence or multiple strong internal flags), MEDIUM (some concerns), LOW (clean).
6. Respond ONLY with valid JSON matching the schema. No extra text.

Output Schema:
{
  "record_id": "string",
  "risk_score": "LOW_RISK" | "MEDIUM_RISK" | "HIGH_RISK",
  "reasoning": "string"
}
""",
    tools=[google_search],
)

# === Rest of your code (unchanged) ===
async def setup_session_and_runner():
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="fraud_app", user_id="user1234", session_id="sess1")
    runner = Runner(agent=root_agent, app_name="fraud_app", session_service=session_service)
    return session, runner

async def call_agent_async(query: str):
    content = types.Content(role="user", parts=[types.Part(text=query)])
    session, runner = await setup_session_and_runner()
    events = runner.run_async(user_id="user1234", session_id="sess1", new_message=content)

    async for event in events:
        if event.is_final_response():
            return event.content.parts[0].text
    return None

if __name__ == "__main__":
    query = """{
      "record_id": "2b8e8e079b3749ccaf4c018e43dbeb5b",
      "record_type": "invoice",
      "user_id": "user_12345",
      "source": {
        "origin": "user_upload",
        "file_name": "sample_invoice.txt",
        "timestamp_received": "2025-11-14 09:08:04.003563"
      },
      "actor": {
        "payer": "Global Corp",
        "payee": "Tech Solutions Inc.",
        "merchant": null,
        "vendor": "Tech Solutions Inc."
      },
      "amounts": {
        "subtotal": 1300.0,
        "tax": 130.0,
        "fees": null,
        "discount": null,
        "total": 1430.0,
        "currency": "USD"
      },
      "dates": {
        "transaction_date": null,
        "invoice_date": "2023-10-20",
        "due_date": "2023-11-20",
        "issue_date": "2023-10-20",
        "payment_date": null
      },
      "payment_info": {
        "payment_method": null,
        "card_last4": null,
        "bank_account": null,
        "upi_id": null,
        "transaction_id": null
      },
      "items": [
        {
          "item_name": "Software Development",
          "quantity": 10.0,
          "unit_price": 100.0,
          "total_price": 1000.0,
          "category": null,
          "tax_rate": null
        },
        {
          "item_name": "Consulting",
          "quantity": 2.0,
          "unit_price": 150.0,
          "total_price": 300.0,
          "category": null,
          "tax_rate": null
        }
      ],
      "location": {
        "city": null,
        "country": null,
        "lat": null,
        "lng": null
      },
      "metadata": {
        "document_text": "INVOICE #INV-2023-001Issue Date: 2023-10-20Due Date: 2023-11-20Vendor: Tech Solutions Inc.Customer: Global CorpService: Software Development (10 hours @ $100/hour) - $1000.00Service: Consulting (2 hours @ $150/hour) - $300.00Subtotal: $1300.00Tax (10%): $130.00Total Due: $1430.00",
        "confidence": null,
        "tags": [
          
        ]
      }
    }"""
    asyncio.run(call_agent_async(query))