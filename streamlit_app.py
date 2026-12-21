"""Streamlit frontend for the fine-tuned Arabic Whisper model.

The model is loaded from a private Hugging Face repository. The app reuses
arasr.whisper_utils.transcribe_file so audio loading, feature extraction,
normalization, and decoding remain consistent with the original project.
"""

from __future__ import annotations

import html
import os
import tempfile
from pathlib import Path

import streamlit as st
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from arasr.whisper_utils import transcribe_file

MODEL_ID = "Aly-adel1555/arabic-whisper-small"
SUPPORTED_EXTENSIONS = ["wav", "mp3", "flac", "ogg"]

st.set_page_config(
    page_title="Arabic Whisper AI",
    page_icon="🎙️",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def load_model(model_id: str, token: str):
    """Load model and processor once per app process."""
    processor = WhisperProcessor.from_pretrained(
        model_id,
        language="arabic",
        task="transcribe",
        token=token,
    )
    model = WhisperForConditionalGeneration.from_pretrained(
        model_id,
        token=token,
    )
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None

    # Streamlit Community Cloud is CPU-hosted; keep CPU threading modest.
    device = torch.device("cpu")
    model.to(device)
    model.eval()
    return processor, model, device


def get_hf_token() -> str:
    try:
        token = st.secrets["HF_TOKEN"]
    except Exception:
        st.error(
            "The Hugging Face access token is missing. Add `HF_TOKEN` in "
            "your Streamlit app's Settings → Secrets, then reboot the app."
        )
        st.stop()
    if not token or not str(token).strip():
        st.error("HF_TOKEN is empty. Add a read-access token in Streamlit Secrets.")
        st.stop()
    return str(token).strip()


def transcribe_uploaded_audio(audio_file, processor, model, device, beams: int) -> str:
    """Write the uploaded bytes to a temporary file for the project helper."""
    suffix = Path(getattr(audio_file, "name", "audio.wav")).suffix.lower()
    if suffix not in {".wav", ".mp3", ".flac", ".ogg"}:
        # st.audio_input returns WAV audio; use .wav when the browser has no suffix.
        if getattr(audio_file, "type", "") == "audio/wav":
            suffix = ".wav"
        else:
            raise ValueError(
                "Unsupported audio format. Please upload WAV, MP3, FLAC, or OGG."
            )

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(audio_file.getvalue())
            temp_path = tmp.name

        # The original helper deliberately transcribes only the first 30 seconds.
        return transcribe_file(
            model,
            processor,
            temp_path,
            device,
            beams=beams,
            fp16=False,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


st.title("🎙️ Arabic Whisper AI")
st.caption("Arabic speech recognition powered by your fine-tuned Whisper-small model")
st.info(
    "Upload an audio file or record from your microphone. The current inference "
    "pipeline transcribes the first 30 seconds of each recording."
)

with st.expander("About this model"):
    st.write(
        "This application uses a fine-tuned multilingual Whisper-small checkpoint "
        "trained for Arabic transcription. The model weights are stored in a "
        "private Hugging Face repository and are loaded securely at runtime."
    )
    st.markdown(f"**Model repository:** `{MODEL_ID}`")

upload_tab, record_tab = st.tabs(["Upload audio", "Record with microphone"])
with upload_tab:
    uploaded_audio = st.file_uploader(
        "Choose an audio file",
        type=SUPPORTED_EXTENSIONS,
        help="Supported formats: WAV, MP3, FLAC, and OGG.",
        key="audio_upload",
    )
with record_tab:
    recorded_audio = st.audio_input("Record Arabic speech", sample_rate=16000)

audio_file = uploaded_audio if uploaded_audio is not None else recorded_audio

beams = st.slider(
    "Beam search width",
    min_value=1,
    max_value=5,
    value=5,
    help="Higher values can improve decoding but are slower, especially on CPU.",
)

if audio_file is not None:
    st.audio(audio_file)

if st.button("Transcribe Arabic audio", type="primary", disabled=audio_file is None):
    hf_token = get_hf_token()
    try:
        with st.spinner("Loading Whisper-small model (first load may take a while)..."):
            processor, model, device = load_model(MODEL_ID, hf_token)

        with st.spinner("Transcribing audio..."):
            transcript = transcribe_uploaded_audio(
                audio_file, processor, model, device, beams
            )

        st.success("Transcription completed")
        st.subheader("Arabic transcription")
        # Escape generated text before rendering RTL HTML.
        safe_transcript = html.escape(transcript or "")
        st.markdown(
            "<div dir='rtl' style='text-align:right; white-space:pre-wrap; "
            "font-size:1.15rem; line-height:1.9; padding:1rem; "
            "border:1px solid rgba(128,128,128,.35); border-radius:.6rem;'>"
            f"{safe_transcript}</div>",
            unsafe_allow_html=True,
        )
        st.text_area(
            "Copy or edit transcription",
            value=transcript,
            height=150,
            key="transcript_copy_area",
        )
        st.download_button(
            "Download transcription (.txt)",
            data=(transcript or "").encode("utf-8"),
            file_name="arabic_transcription.txt",
            mime="text/plain; charset=utf-8",
        )
    except Exception as exc:
        st.error("Transcription failed. See the technical message below.")
        st.exception(exc)

st.divider()
st.caption("Research / university demonstration · Fine-tuned Whisper-small · Arabic transcription")
