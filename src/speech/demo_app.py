
"""
Arabizi StudyMate - Voice Demo

Audio -> Whisper -> Arabizi -> NLU -> RAG -> Groq

Run from project root:
    streamlit run src/speech/demo_app.py
"""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.application.conversational_pipeline import ConversationalPipeline
from src.speech.speech_to_text import speech_to_arabizi


st.set_page_config(
    page_title="Arabizi StudyMate - Voice Demo",
    page_icon="🎙️"
)

st.title("🎙️ Arabizi StudyMate")
st.write("Speak in Tunisian and get an intelligent study assistant response.")


@st.cache_resource
def load_pipeline():
    return ConversationalPipeline()


if "tests" not in st.session_state:
    st.session_state.tests = []

if "last_audio" not in st.session_state:
    st.session_state.last_audio = None


audio = st.audio_input("Record your message")

if audio is not None:

    data = audio.getvalue()
    digest = hashlib.md5(data).hexdigest()

    if digest != st.session_state.last_audio:

        st.session_state.last_audio = digest

        with st.spinner("Processing your voice..."):

            outcome = speech_to_arabizi(data)

            entry = {
                "message": outcome.get("arabizi_text", ""),
                "result": None,
                "error": None
            }

            if outcome["ok"]:

                try:
                    entry["result"] = load_pipeline().answer_question(
                        outcome["arabizi_text"]
                    )

                except Exception as error:
                    entry["error"] = str(error)

            else:
                entry["error"] = outcome["error"]

            st.session_state.tests.append(entry)


if st.session_state.tests and st.button("Clear history"):
    st.session_state.tests = []
    st.session_state.last_audio = None
    st.rerun()


for index, entry in enumerate(st.session_state.tests, start=1):

    st.divider()
    st.subheader(f"TEST {index}")

    if entry["error"]:
        st.error(entry["error"])
        continue

    result = entry["result"]

    st.markdown(f"**User (Arabizi):** {entry['message']}")

    st.markdown(f"**Normalized text:** {result['normalized_text']}")

    st.markdown(f"**Tokens:** {result['tokens']}")

    st.markdown(f"**Predicted intent:** {result['intent']}")

    st.markdown(f"**Predicted emotion:** {result['emotion']}")

    st.markdown("**Retrieved documents:**")

    for doc in result["retrieved_documents"]:
        title = doc["metadata"].get("title", doc["id"])
        st.write(f"- {title}")

    st.success("StudyMate response:")
    st.info(result["response"])
