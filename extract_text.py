import streamlit as st
import os
import json
from st_audiorec import st_audiorec
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables (e.g., GEMINI_API_KEY)
load_dotenv()

# Configure the Generative AI client
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
except AttributeError as e:
    st.error(
        "GEMINI_API_KEY not found. Please ensure it's set in your .env file."
    )
    st.stop()
except Exception as e:
    st.error(f"Error configuring Google AI: {e}")
    st.stop()


def process_financial_documents(
    pdf_bytes: bytes | None,
    image_bytes: bytes | None,
    image_mime_type: str | None,
    audio_bytes: bytes | None,
    model_name: str = "gemini-2.5-flash-lite",
) -> str:
    """
    Sends all provided documents (PDF, image, audio) to Gemini
    in a single request and asks for a consolidated JSON output.
    """

    if not (pdf_bytes or image_bytes or audio_bytes):
        return '{"error":"No documents provided for processing."}'

    # Use the combined prompt, optimized for a single multimodal request
    prompt = """
You are an expert financial document processing assistant. Analyze the following financial documents (which may include PDF, image, and audio files) and extract, consolidate, and normalize all information.

The inputs will be marked with tags like '--- PDF DOCUMENT ---', '--- IMAGE DOCUMENT ---', or '--- AUDIO DOCUMENT ---'.

Your goal is to produce a single, valid JSON output and nothing else.

Rules:

1.  **Output valid JSON only** (no explanations, no "```json" markers).
2.  If all sources describe the *same* document, return a **single JSON object**.
3.  If they describe *multiple separate* financial documents, return a **JSON array of objects**.
4.  For each document object, include these top-level fields (use `null` where absent):
    * `document_type`: (e.g., "invoice", "receipt", "statement")
    * `document_date`: "YYYY-MM-DD"
    * `due_date`: "YYYY-MM-DD"
    * `currency`: (e.g., "USD", "EUR")
    * `vendor`: { "name": "...", "address": "...", "contact": "...", "tax_id": "..." }
    * `customer`: { "name": "...", "address": "...", "account_id": "..." }
    * `invoice_number`: "..."
    * `purchase_order_number`: "..."
    * `category`: (Context-derived, e.g., "software subscription", "corporate dining", "office supplies")
    * `line_items`: [
        { 
          "description": "...", 
          "quantity": 1.0, 
          "unit_price": 100.0, 
          "line_total": 100.0, 
          "tax_amount": 5.0, 
          "discount": 0.0,
          "sources": ["PDF"] 
        }
      ]
    * `subtotal`: 100.0
    * `total_tax`: 5.0
    * `total_fees`: 0.0
    * `amount_due`: 105.0
    * `amount_paid`: 0.0
    * `context`: "Brief reason/purpose for the transaction."
    * `sources`: An object mapping *each field name* to an array of source tags.
        * **Example**: { "invoice_number": ["PDF", "IMAGE"], "amount_due": ["AUDIO"] }
    * `confidence`: A 0.0–1.0 score for the accuracy of this consolidated object.
    * `notes`: "Explain any ambiguities or grouping uncertainties here."

5.  **Use these exact source tags for attribution:** "PDF", "IMAGE", "AUDIO".
6.  Normalize all numeric fields to numbers (no currency symbols).
7.  Do not invent values.

Return only the JSON result.
"""

    # Build the contents list for the single API call
    contents_list = [prompt]

    if pdf_bytes:
        contents_list.append("--- PDF DOCUMENT ---")
        contents_list.append({"mime_type": "application/pdf", "data": pdf_bytes})

    if image_bytes and image_mime_type:
        contents_list.append("--- IMAGE DOCUMENT ---")
        contents_list.append({"mime_type": image_mime_type, "data": image_bytes})

    if audio_bytes:
        # st_audiorec returns wav bytes
        contents_list.append("--- AUDIO DOCUMENT ---")
        contents_list.append({"mime_type": "audio/wav", "data": audio_bytes})

    # Call the model
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(contents_list)
        return response.text
    except Exception as e:
        st.error(f"Error calling Generative AI: {e}")
        return f'{{"error":"API call failed: {str(e)}" }}'


# --------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------

st.set_page_config(layout="wide")
st.title("Multimodal Financial Document Extractor 🧾🎙️📷")
st.markdown(
    "Upload a PDF, an image, and/or record audio. The AI will process all inputs at once and extract the financial data into a single JSON."
)

# Initialize session state for inputs
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
if "image_bytes" not in st.session_state:
    st.session_state.image_bytes = None
if "image_mime" not in st.session_state:
    st.session_state.image_mime = None
if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = None

# --- Input Columns ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Upload Documents")
    pdf_file = st.file_uploader(
        "Upload PDF Invoice/Receipt", type=["pdf"]
    )
    if pdf_file:
        st.session_state.pdf_bytes = pdf_file.getvalue()
        st.success(f"Loaded `{pdf_file.name}`")

    image_file = st.file_uploader(
        "Upload Image Invoice/Receipt", type=["png", "jpg", "jpeg"]
    )
    if image_file:
        st.session_state.image_bytes = image_file.getvalue()
        st.session_state.image_mime = image_file.type
        st.success(f"Loaded `{image_file.name}`")
        st.image(st.session_state.image_bytes, width=300)

with col2:
    st.subheader("Record Audio")
    st.write("Read out the key details (e.g., 'This is an invoice from... for... due on...')")
    wav_audio_data = st_audiorec()

    if wav_audio_data:
        st.session_state.audio_bytes = wav_audio_data
        st.success("Audio snippet recorded!")
        st.audio(st.session_state.audio_bytes, format="audio/wav")

st.divider()

# --- Processing and Output ---
if st.button("Process Documents", type="primary", use_container_width=True):
    if (
        not st.session_state.pdf_bytes
        and not st.session_state.image_bytes
        and not st.session_state.audio_bytes
    ):
        st.warning("Please upload at least one document or record audio.")
    else:
        with st.spinner(
            "Calling Gemini... Analyzing all documents in one go..."
        ):
            json_output_str = process_financial_documents(
                st.session_state.pdf_bytes,
                st.session_state.image_bytes,
                st.session_state.image_mime,
                st.session_state.audio_bytes,
            )

            st.subheader("Extraction Result")
            try:
                # Try to parse and pretty-print the JSON
                json_data = json.loads(json_output_str)
                st.json(json_data)
            except json.JSONDecodeError:
                # If it's not valid JSON, show the raw text
                st.error(
                    "Model did not return valid JSON. Showing raw output:"
                )
                st.text(json_output_str)
            except Exception as e:
                st.error(f"An error occurred while displaying output: {e}")
                st.text(json_output_str)