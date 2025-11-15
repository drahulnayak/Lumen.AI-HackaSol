import mimetypes
import json
import re
import google.generativeai as genai
import os

from dotenv import load_dotenv
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ------------------------------------------------------------------ #
# Clean JSON block
# ------------------------------------------------------------------ #
def clean_json_block(text: str) -> str:
    if not isinstance(text, str):
        return text
    return re.sub(r"^\s*```(?:json)?\s*|```?\s*$", "", text, flags=re.IGNORECASE).strip()


def is_valid_transaction(obj):
    return isinstance(obj, dict) and bool(obj)


# ------------------------------------------------------------------ #
# Unified extractor for FastAPI
# ------------------------------------------------------------------ #

def process_all_inputs_at_once(
    uploaded_files_bytes: list,
    recorded_audio_bytes: bytes | None,
    typed_text: str | None,
    model_name="gemini-2.5-flash-lite"
) -> str:

    prompt = """You are an expert financial document processing assistant.
Analyze all provided sources ... (same prompt as Streamlit version)"""

    contents_list = [prompt]

    # Uploaded files
    if uploaded_files_bytes:
        for f in uploaded_files_bytes:
            mime = mimetypes.guess_type(f["filename"])[0] or f["content_type"]
            data = f["data"]

            if mime.startswith("image/"):
                tag = "--- SOURCE: UPLOADED_IMAGE ---"
            elif mime == "application/pdf":
                tag = "--- SOURCE: UPLOADED_PDF ---"
            elif mime.startswith("audio/"):
                tag = "--- SOURCE: UPLOADED_AUDIO ---"
            elif mime == "text/plain":
                contents_list.append("--- SOURCE: TYPED_TEXT ---")
                contents_list.append(data.decode("utf-8"))
                continue
            else:
                continue

            contents_list.append(tag)
            contents_list.append({"mime_type": mime, "data": data})

    if recorded_audio_bytes:
        contents_list.append("--- SOURCE: RECORDED_AUDIO ---")
        contents_list.append({"mime_type": "audio/wav", "data": recorded_audio_bytes})

    if typed_text and typed_text.strip():
        contents_list.append("--- SOURCE: TYPED_TEXT ---")
        contents_list.append(typed_text.strip())

    if len(contents_list) == 1:
        return '{"error":"no input provided"}'

    model = genai.GenerativeModel(model_name)
    response = model.generate_content(contents_list)

    return response.text
