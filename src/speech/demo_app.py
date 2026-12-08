"""Demo page: speak -> Arabizi text -> existing NLU pipeline (like test_pipeline.py).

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

from src.application.nlu_pipeline import StudyMatePipeline
from src.speech.speech_to_text import speech_to_arabizi

st.set_page_config(page_title="Arabizi StudyMate - Démo voix", page_icon="🎙️")
st.title("🎙️ Arabizi StudyMate - Démo voix")
st.write("Parle en tunisien : chaque message est ajouté à la liste de tests et passé dans le pipeline.")


@st.cache_resource
def load_pipeline() -> StudyMatePipeline:
    return StudyMatePipeline()


if "tests" not in st.session_state:
    st.session_state.tests = []
if "last_audio" not in st.session_state:
    st.session_state.last_audio = None

audio = st.audio_input("Enregistre ton message")

if audio is not None:
    data = audio.getvalue()
    digest = hashlib.md5(data).hexdigest()
    if digest != st.session_state.last_audio:  # process each recording only once
        st.session_state.last_audio = digest
        with st.spinner("Traitement en cours..."):
            outcome = speech_to_arabizi(data)
            entry = {"message": outcome["arabizi_text"], "result": None, "error": None}
            if outcome["ok"]:
                try:
                    entry["result"] = load_pipeline().process_message(outcome["arabizi_text"])
                except Exception as error:
                    entry["error"] = f"Erreur du pipeline: {error}"
            else:
                entry["error"] = outcome["error"]
            st.session_state.tests.append(entry)

if st.session_state.tests and st.button("Vider la liste"):
    st.session_state.tests = []
    st.rerun()

for index, entry in enumerate(st.session_state.tests, start=1):
    st.divider()
    st.subheader(f"TEST {index}")
    if entry["error"]:
        st.error(entry["error"])
        continue
    result = entry["result"]
    st.markdown(f"**User :** {entry['message']}")
    st.markdown(f"**Normalized :** {result['normalized_text']}")
    st.markdown(f"**Tokens :** {result['tokens']}")
    st.markdown(f"**Predicted intent :** {result['intent']}")
    st.markdown(f"**Predicted emotion :** {result['emotion']}")
    st.markdown(f"**Strategy :** {result['strategy']}")
    st.info(f"StudyMate : {result['response']}")