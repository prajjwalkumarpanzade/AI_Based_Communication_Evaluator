# Communication Evaluator (Streamlit + OpenAI)

A small Streamlit app for students: record or upload audio, get speech-to-text, and get an AI evaluation of your communication.

## What the app does

1. **Input**: You either record with your microphone or upload an audio file (e.g. WAV, MP3).
2. **Speech-to-Text**: The app sends the audio to OpenAI Whisper and shows you the transcript.
3. **Evaluation**: You can then ask an OpenAI chat model to evaluate the transcript (clarity, structure, language, suggestions).

The code in `app.py` is written in **steps (Step 1, Step 2, ...)** so you can explain it section by section in class.

## Prerequisites

- Python 3.9 or higher
- An OpenAI API key from [platform.openai.com](https://platform.openai.com) (billing must be enabled for API use)

## Setup

1. Open a terminal in the project folder.

2. Create and activate a virtual environment (recommended):

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Create a `.env` file in the project root with your OpenAI API key:

   ```
   OPENAI_API_KEY=sk-your-key-here
   ```

5. Run the app:

   ```bash
   streamlit run app.py
   ```

6. Open the URL shown in the terminal (usually `http://localhost:8501`).

## Teaching outline (matching comments in `app.py`)

| Step | Topic |
|------|--------|
| 1 | Imports: Streamlit for UI, OpenAI client, dotenv for .env |
| 2 | Page config and title |
| 3 | Getting the API key from .env and creating the OpenAI client |
| 4 | Choosing input mode: record vs upload |
| 5 | Getting audio: `st.audio_input` for recording, `st.file_uploader` for upload; session state |
| 6 | Speech-to-Text: calling `client.audio.transcriptions.create()` with Whisper |
| 7 | Showing the transcript in the UI |
| 8 | Evaluation: calling `client.chat.completions.create()` with a system prompt (communication coach) |
| 9 | Showing the evaluation result |

## File structure

```
AIT/
  app.py           # Main Streamlit app (step-by-step comments)
  requirements.txt # streamlit, openai, python-dotenv
  README.md        # This file
  .env             # OPENAI_API_KEY (required)
```

## Notes for students

- The app uses **OpenAI Whisper** for transcription and **GPT-4o-mini** for evaluation (you can change the model name in the code).
- Set **OPENAI_API_KEY** in `.env`; the app does not use the sidebar for the key.
- API usage is paid; monitor usage in your OpenAI account.
