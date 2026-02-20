"""
Communication Evaluator

Flow: User speaks/reads OR uploads audio -> Speech-to-Text (Whisper) -> Evaluate communication (GPT).
Each section is marked with Step 1, Step 2, ... for easy teaching.
"""

# =============================================================================
# Step 1: Import required libraries
# =============================================================================
# streamlit: builds the web interface (buttons, upload, display)
# openai: calls OpenAI APIs for speech-to-text and text evaluation
# dotenv: loads OPENAI_API_KEY from .env file
# json: parse the structured evaluation response
# re: fix common LLM JSON mistakes before parsing
import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


# =============================================================================
# Step 2: Configure the Streamlit page and set the title
# =============================================================================
# This runs once when the app loads. Title and layout are set here.
st.set_page_config(
    page_title="Communication Evaluator",
    layout="wide",
)
st.title("Communication Evaluator")
st.markdown(
    "Record your voice or upload an audio file. We will transcribe it and "
    "evaluate your communication."
)


# =============================================================================
# Step 3: Get the OpenAI API key from .env
# =============================================================================
# load_dotenv() (called in Step 1) reads OPENAI_API_KEY from the .env file.
# Without a valid key in .env, the OpenAI API calls will fail.
def get_openai_client():
    """Create OpenAI client using OPENAI_API_KEY from .env."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        st.warning("Set OPENAI_API_KEY in your .env file to use the app.")
        return None
    return OpenAI(api_key=api_key)


# =============================================================================
# Step 4: Let the user choose how to provide audio (record or upload)
# =============================================================================
# Two options: record using the microphone (Streamlit's built-in widget) or
# upload an existing audio file. We store the choice in session state.
input_mode = st.radio(
    "How do you want to provide your audio?",
    options=["Record with microphone", "Upload an audio file"],
    horizontal=True,
)

# This variable will hold the audio data we pass to the Speech-to-Text API.
audio_source = None
# Step 5 (continued): Use session state so transcript and evaluation persist when
# the app reruns (Streamlit reruns the script on every user action).
if "transcript" not in st.session_state:
    st.session_state.transcript = None
if "evaluation_text" not in st.session_state:
    st.session_state.evaluation_text = None
if "evaluation_json" not in st.session_state:
    st.session_state.evaluation_json = None
transcript = st.session_state.transcript
evaluation_text = st.session_state.evaluation_text
evaluation_json = st.session_state.evaluation_json


# =============================================================================
# Step 5: Get the audio - either by recording or by file upload
# =============================================================================
if input_mode == "Record with microphone":
    # Step 5a: Use Streamlit's audio_input widget to record from the microphone.
    # The browser will ask for microphone permission. Result is an UploadedFile.
    st.subheader("Record your speech")
    recorded_audio = st.audio_input("Click to start recording", label_visibility="collapsed")
    if recorded_audio:
        audio_source = recorded_audio
        st.success("Recording received. You can now run Speech-to-Text below.")

else:
    # Step 5b: Use file_uploader so the user can upload WAV, MP3, etc.
    st.subheader("Upload an audio file")
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "m4a", "webm", "mpga", "mpeg", "mp4"],
        label_visibility="collapsed",
    )
    if uploaded_file:
        audio_source = uploaded_file
        st.success("File uploaded. You can now run Speech-to-Text below.")


# =============================================================================
# Step 6: Speech-to-Text (transcription) using OpenAI Whisper
# =============================================================================
# We send the audio to OpenAI's Whisper model. It returns the spoken text.
# We only call the API when we have audio and an API key.
if audio_source and st.button("Run Speech-to-Text (Transcribe)"):
    client = get_openai_client()
    if client:
        with st.spinner("Transcribing your audio..."):
            try:
                # Whisper API expects a file-like object. Streamlit's UploadedFile
                # and audio_input both provide read() so we can pass them.
                # We use model "whisper-1" for transcription.
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_source,
                    response_format="text",
                )
                # When response_format is "text", the API returns an object with .text.
                transcript = response.text if hasattr(response, "text") else str(response)
                st.session_state.transcript = transcript
            except Exception as e:
                st.error(f"Transcription failed: {e}")
                st.session_state.transcript = None


# =============================================================================
# Step 7: Show the transcript to the user
# =============================================================================
transcript = st.session_state.transcript
if transcript is not None:
    st.subheader("Transcript (what was said)")
    st.text_area("Transcribed text", value=transcript, height=150, disabled=True)


# =============================================================================
# Step 8: Evaluate spoken communication using structured JSON output
# =============================================================================
# We send the transcript with a prompt that asks for scores and reasons per
# parameter. The model returns valid JSON; we parse and display it in Step 9.
EVALUATION_SYSTEM_PROMPT = """You are a spoken communication skills evaluator.
The input is a raw speech transcript including filler words.

For each parameter, return a single text block in the format:

Score: X/10
Reason: <short explanation>

Return ONLY valid JSON with these keys:
Confidence, Fluency, Clarity, Engagement, Professionalism, Grammar, Structure, Conciseness, Filler_Analysis, Vocal_Confidence, Improvements

Rules:
- Use double quotes for all JSON keys and string values.
- Inside a string value, use backslash-n (\\n) for line breaks, not actual newlines.
- Improvements must be returned only under the key Improvements.
- Improvements must be a numbered list (1-3).
- Do NOT repeat improvement points inside other fields.
- Filler_Analysis must include frequency, examples, and impact.
- No trailing commas after the last item in an object or array."""

if transcript and st.button("Evaluate my communication"):
    client = get_openai_client()
    if client:
        with st.spinner("Evaluating your communication..."):
            try:
                user_message = f"Speech:\n{transcript}"
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
                        {"role": "user", "content": user_message},
                    ],
                    max_tokens=1500,
                    response_format={"type": "json_object"},
                )
                raw_content = response.choices[0].message.content
                st.session_state.evaluation_text = raw_content
                # Parse JSON: extract from markdown if present, then fix common LLM errors.
                content = raw_content.strip()
                if content.startswith("```"):
                    content = content.split("```")[1]
                    if content.startswith("json"):
                        content = content[4:]
                    content = content.strip()
                # Fix trailing commas (invalid in JSON) e.g. "key": "value", } -> }
                content = re.sub(r",\s*([}\]])", r"\1", content)
                parsed = json.loads(content)
                st.session_state.evaluation_json = parsed
            except json.JSONDecodeError as e:
                st.error(
                    f"Evaluation returned invalid JSON: {e}. "
                    "The model may have used commas or newlines incorrectly inside values."
                )
                st.session_state.evaluation_json = None
                with st.expander("Show raw response"):
                    st.text(raw_content)
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                st.session_state.evaluation_text = None
                st.session_state.evaluation_json = None


# =============================================================================
# Step 9: Display the evaluation result (structured by parameter)
# =============================================================================
# Renders each parameter as a card: score (X/10) and reason. Handles both
# string values (legacy) and nested { "Score": ..., "Reason": ... } from the API.
def _format_score(score_val):
    """Turn API score into a consistent X/10 display."""
    if score_val is None:
        return "-/10"
    if isinstance(score_val, str):
        s = score_val.strip()
        return s if s else "-/10"
    if isinstance(score_val, (int, float)):
        x = float(score_val)
        if 0 < x < 1:
            return f"{int(round(x * 10))}/10"
        if 1 <= x <= 10:
            return f"{int(x)}/10"
        return f"{int(x)}/10"
    return "-/10"


def _score_numeric(score_val):
    """Extract a 0-10 numeric score for color logic."""
    if score_val is None:
        return 0
    if isinstance(score_val, (int, float)):
        x = float(score_val)
        return min(10, max(0, x * 10 if 0 < x < 1 else x))
    try:
        s = str(score_val).split("/")[0].strip()
        return float(s) if s else 0
    except (ValueError, TypeError):
        return 0


def _score_color(score_val):
    """Return a color hint for score (green / orange / red) for badges."""
    x = _score_numeric(score_val)
    if x >= 8:
        return "green"
    if x >= 6:
        return "orange"
    return "red"


def _render_parameter_value(key, val):
    """Render one parameter value: string or dict with Score/Reason or Filler_Analysis."""
    if val is None:
        return
    if isinstance(val, str):
        st.markdown(val)
        return
    if not isinstance(val, dict):
        st.markdown(str(val))
        return
    if key == "Filler_Analysis":
        if "frequency" in val:
            st.markdown(f"**Frequency:** {val['frequency']}")
        if "examples" in val:
            ex = val["examples"]
            ex_str = ", ".join(ex) if isinstance(ex, list) else str(ex)
            st.markdown(f"**Examples:** {ex_str}")
        if "impact" in val:
            st.markdown(f"**Impact:** {val['impact']}")
        return
    score = val.get("Score") or val.get("score")
    reason = val.get("Reason") or val.get("reason") or ""
    if score is not None:
        score_str = _format_score(score)
        color = _score_color(score)
        st.markdown(f"**Score:** :{color}[{score_str}]  ")
    if reason:
        st.markdown(f"**Reason:** {reason}")


evaluation_json = st.session_state.evaluation_json
evaluation_text = st.session_state.evaluation_text
if evaluation_json:
    st.subheader("Communication evaluation")
    score_keys = [
        "Confidence", "Fluency", "Clarity", "Engagement", "Professionalism",
        "Grammar", "Structure", "Conciseness", "Filler_Analysis", "Vocal_Confidence",
    ]
    # Build a short score summary for the top (only Score/X format params).
    score_only_keys = [k for k in score_keys if k != "Filler_Analysis"]
    score_tuples = []
    for key in score_only_keys:
        val = evaluation_json.get(key)
        if isinstance(val, dict):
            s = val.get("Score") or val.get("score")
            score_tuples.append((key.replace("_", " ").title(), _format_score(s)))
        elif isinstance(val, str) and "/10" in val:
            score_tuples.append((key.replace("_", " ").title(), val[: val.index("/10") + 3]))
    if score_tuples:
        cols = st.columns(min(len(score_tuples), 5))
        for i, (label, score_str) in enumerate(score_tuples):
            cols[i % len(cols)].metric(label, score_str)
        st.divider()
    for key in score_keys:
        if key not in evaluation_json or evaluation_json[key] is None:
            continue
        label = key.replace("_", " ").title()
        with st.container():
            st.markdown(f"**{label}**")
            _render_parameter_value(key, evaluation_json[key])
            st.divider()
    if "Improvements" in evaluation_json and evaluation_json["Improvements"]:
        st.subheader("Improvements")
        improvements = evaluation_json["Improvements"]
        if isinstance(improvements, str):
            st.markdown(improvements)
        else:
            items = improvements if isinstance(improvements, list) else [improvements]
            for i, item in enumerate(items, start=1):
                text = item.strip().lstrip("0123456789.").strip() if isinstance(item, str) else str(item)
                st.markdown(f"{i}. {text}")
elif evaluation_text:
    st.subheader("Communication evaluation")
    st.markdown(evaluation_text)
