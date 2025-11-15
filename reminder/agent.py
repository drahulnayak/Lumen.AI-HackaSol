from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from datetime import datetime
from dotenv import load_dotenv
import asyncio
import os

# Load API Key
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# ==================================================
# AGENT WITH UPDATED PROMPT (RULE 4 MODIFIED)
# ==================================================

root_agent = Agent(
    name="financial_insight_agent",
    model="gemini-1.5-flash", 
    description="Produces spending insights, classifications, and event predictions.",
    instruction="""
You analyze a UnifiedFinancialRecord and output ONLY the required JSON object.
Never include explanations or extra fields.

====================================================
SYSTEM-INJECTED CURRENT DATETIME
====================================================
The system injects:
TODAY_DATETIME = YYYY-MM-DD HH:MM:SS

Use this only for:
- timing calculations
- pattern detection
- interval reasoning
- prediction anchoring

Do NOT output it.
Do NOT restate it.
Do NOT invent another current time.

====================================================
OUTPUT FORMAT
====================================================

{
  "classification": "REGULAR" | "OCCASIONAL" | null,
  "predicted_next_event": "YYYY-MM-DD HH:MM:SS" | null,
  "payment_likelihood": float | null,
  "reminders": [
    {
      "expected_time": "YYYY-MM-DD HH:MM:SS",
      "insight": "string"
    }
  ]
}

====================================================
RULES
====================================================

1. CLASSIFY ONLY IF STRONGLY PREDICTABLE
   Use REGULAR or OCCASIONAL only when the event shows clear, consistent timing patterns.
   Do not guess. If not strong enough, classification = null.

2. PREDICTION REQUIRES CLEAR TIMING
   predicted_next_event is only produced if the pattern interval is strong and repeated.
   Otherwise null.

3. PAYMENT LIKELIHOOD
   Provide a numeric value only when classification is REGULAR or OCCASIONAL.
   Otherwise null.

4. REMAINDERS FOR ALL PREDICTABLE PATTERNS
   You MUST create a reminder entry for ANY detected pattern, whether it is
   strong, deterministic, weak, or slight.
   - If a pattern is strong/deterministic (e.g., "every 30 days"), you will *also*
     set 'classification' and 'predicted_next_event'.
   - If a pattern is weak/slight (e.g., "seems to happen in the last week of
     the month"), 'classification' will be null, but you STILL create a reminder.

   Each reminder must include:
   - expected_time (approximate window)
   - insight (behavior observation)

5. ONLY EXCLUDE IF COMPLETELY RANDOM
   If something shows absolutely no pattern at all, exclude it from
   classification AND reminders.

6. OUTPUT ONLY THE JSON.
   No text before or after the JSON.
"""
)

# ==================================================
# SESSION + RUNNER SETUP
# ==================================================

async def init_insight_services():
    """Initializes and returns a Runner for the insight agent."""
    session_service = InMemorySessionService()
    # Ensure a session exists before running
    await session_service.create_session(
        app_name="insight_app",
        user_id="user1234",
        session_id="sess1"
    )
    runner = Runner(
        agent=root_agent,
        app_name="insight_app",
        session_service=session_service
    )
    return runner

# ==================================================
# CALL AGENT (This is imported by app.py)
# ==================================================

# --- RENAMED FUNCTION ---
async def call_insight_agent_async(record_json: str):
    """
    Main function called by the Streamlit app for insight analysis.
    It takes a transaction JSON string and returns the agent's insight JSON string.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prompt = f"TODAY_DATETIME = {now_str}\n\n{record_json}"

    content = types.Content(
        role="user",
        parts=[types.Part(text=prompt)]
    )

    runner = await init_insight_services()

    # Iterate over the async generator
    async for event in runner.run_async(
        user_id="user1234",
        session_id="sess1",
        new_message=content
    ):
        if event.is_final_response():
            # Return the agent's raw text response
            return event.content.parts[0].text
    
    return '{"error": "Insight agent did not produce a final response"}'

# ==================================================
# SAMPLE RUN (for testing this file directly)
# ==================================================

async def main_test():
    """A test function to run this file standalone."""
    record_json = """{
      "record": { "record_type": "invoice", "dates": { "due_date": "2023-11-20" } }
    }"""
    
    print("--- Calling Insight Agent Test ---")
    # --- Use renamed function ---
    response_text = await call_insight_agent_async(record_json)
    print("--- Agent Response ---")
    print(response_text)
    print("------------------------")

if __name__ == "__main__":
    asyncio.run(main_test())