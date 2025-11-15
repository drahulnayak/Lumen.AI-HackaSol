import streamlit as st
import json
import os
import asyncio
import re
import pandas as pd

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types
from dotenv import load_dotenv

# ==============================================================
# ENVIRONMENT
# ==============================================================
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# ==============================================================
# PATHS
# ==============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)

TRANSACTION_DB = os.path.join(ROOT_DIR, "transactions_db.json")
PROFILE_MEMORY = os.path.join(ROOT_DIR, "behavioural_profile_history.json")
EVENT_MEMORY = os.path.join(ROOT_DIR, "predicted_events_history.json")
MODEL_STATE_FILE = os.path.join(ROOT_DIR, "model_state.json")

# ==============================================================
# HELPERS
# ==============================================================

def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_transaction_db():
    return load_json(TRANSACTION_DB, [])


def load_memory():
    profile = load_json(PROFILE_MEMORY, {"profile": ""})
    events = load_json(EVENT_MEMORY, {"events": []})
    model_state = load_json(MODEL_STATE_FILE, {"history": []})
    return profile, events, model_state


def save_memory(profile_mem, events_mem, model_state):
    save_json(PROFILE_MEMORY, profile_mem)
    save_json(EVENT_MEMORY, events_mem)
    save_json(MODEL_STATE_FILE, model_state)


def clean_json_block(text: str) -> str:
    if not isinstance(text, str):
        return text
    return re.sub(r"^\s*```(?:json)?\s*|```?\s*$", "", text, flags=re.IGNORECASE).strip()

# ==============================================================
# BEHAVIOURAL AGENT
# ==============================================================

root_agent = Agent(
    name="Behavioural_Analyst_agent",
    model="gemini-2.5-flash-lite",
    description="Incremental behavioural analysis agent.",
    instruction="""
Your task is to update a user’s behavioral profile based on their latest transaction. Only relevant and important details should be added. Focus exclusively on recurring spending habits, subscriptions, or meaningful behavioral changes reflected in the new transaction.

Update the Behavioral Profile:

- Add only significant details that represent actual spending behavior patterns. Examples include newly observed subscriptions, repeated spending categories, or visible changes in habits.
- Exclude one‑off or irrelevant transaction details. Update the profile only when the transaction reinforces an existing pattern or introduces a meaningful recurring behavior.

Detect Patterns and Subscriptions:

- Identify recurring habits such as regular food delivery, monthly subscriptions, or consistent category‑level spending.
- Add subscriptions or recurring expenses only when they are clearly relevant and visible from the latest transaction.

Predict Future Events:

- Predict future behavior strictly based on meaningful and recurring patterns.
- Avoid predictions based on isolated, non‑recurring purchases.

Output JSON Format:

{
  "updated_profile": "...",
  "new_predictions": [...],
  "explanation": "...",
  "updated_model_state": [...]
}

Guidelines:

- updated_profile: Only include the most relevant behavioral insights that influence long‑term spending habits.
- new_predictions: Base predictions only on established, recurring patterns.
- explanation: Briefly state what changed and why these updates matter.
- updated_model_state: Store only the essential changes that reflect important behavioral updates.
""",
    tools=[google_search],
)


async def setup_session_and_runner():
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="behavioural_app",
        user_id="user1234",
        session_id="sess1"
    )
    return Runner(agent=root_agent, app_name="behavioural_app", session_service=session_service)


async def call_agent_async(payload: dict):
    content = types.Content(role="user", parts=[types.Part(text=json.dumps(payload))])
    runner = await setup_session_and_runner()

    events = runner.run_async(
        user_id="user1234",
        session_id="sess1",
        new_message=content
    )

    async for event in events:
        if event.is_final_response():
            return event.content.parts[0].text

    return None

# ==============================================================
# STREAMLIT PAGE
# ==============================================================

def main():
    st.set_page_config(page_title="Behavioural Memory Engine", layout="wide")
    st.title("🧠 Behavioural Analysis with Persistent Memory")

    transactions = load_transaction_db()
    if not transactions:
        st.info("No transactions found.")
        return

    profile_mem, events_mem, model_state = load_memory()

    st.sidebar.header("Memory Status")
    st.sidebar.write("Profile length:", len(profile_mem.get("profile", "")))
    st.sidebar.write("Stored events:", len(events_mem.get("events", [])))
    st.sidebar.write("State records:", len(model_state.get("history", [])))

    st.subheader("📁 Select a Transaction")

    tx_options = {f"{i+1}. {tx.get('record_id','no-id')}": tx for i, tx in enumerate(transactions)}
    selected_label = st.selectbox("Choose transaction:", list(tx_options.keys()))
    selected_tx = tx_options[selected_label]

    left, right = st.columns(2)

    with left:
        st.write("### Raw Transaction")
        st.json(selected_tx)

    with right:
        st.write("### Behavioural Engine")

        if st.button("Run Agent with Memory"):
            payload = {
                "memory_profile": profile_mem.get("profile", ""),
                "previous_events": events_mem.get("events", []),
                "model_state": model_state.get("history", []),
                "new_transaction": selected_tx,
            }

            with st.spinner("Analysing..."):
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                raw = loop.run_until_complete(call_agent_async(payload))

            if not raw:
                st.warning("No response from agent.")
                return

            cleaned = clean_json_block(raw)

            try:
                parsed = json.loads(cleaned)
            except Exception:
                st.error("Model returned invalid JSON.")
                st.write("Raw output:")
                st.text(raw)
                st.write("Cleaned output:")
                st.text(cleaned)
                return

            updated_profile = parsed.get("updated_profile", "")
            new_predictions = parsed.get("new_predictions", [])
            explanation = parsed.get("explanation", "")
            updated_state = parsed.get("updated_model_state", [])

            st.write("#### Updated Behavioural Profile")
            st.write(updated_profile)

            st.write("#### Possible Future Events")
            st.json(new_predictions)

            st.write("#### Model Explanation")
            st.write(explanation)

            with st.expander("Raw Model Output"):
                st.text(raw)

            profile_mem["profile"] = updated_profile
            events_mem["events"].extend(new_predictions)
            model_state["history"].extend(updated_state)

            save_memory(profile_mem, events_mem, model_state)

            st.success("Memory updated!")

    st.markdown("---")
    st.subheader("📦 Memory Viewer")

    colA, colB, colC = st.columns(3)

    with colA:
        st.write("### Behavioural Profile")
        st.write(profile_mem.get("profile", ""))

    with colB:
        st.write("### All Predicted Events")
        st.json(events_mem.get("events", []))

    with colC:
        st.write("### Model State")
        st.json(model_state.get("history", []))


if __name__ == "__main__":
    main()
