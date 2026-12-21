# Arabic Whisper AI — Streamlit deployment

This is a Streamlit frontend for the fine-tuned Arabic Whisper-small checkpoint in the private Hugging Face repository:

`Aly-adel1555/arabic-whisper-small`

The app reuses `arasr.whisper_utils.transcribe_file` from the original project so it keeps the same audio-loading, feature-extraction, text-normalization, and decoding path. The original helper processes up to the first 30 seconds of audio.

## 1. Files to put in your GitHub repository

Copy these files/folders into the root of a new GitHub repository:

- `streamlit_app.py` (this bundle)
- `requirements.txt` (this bundle)
- `.streamlit/config.toml` (this bundle)
- `.gitignore` (this bundle)
- **The complete `arasr/` folder from your original Kaggle project** at `/kaggle/working/whisper_asr/arasr/`.

Do not upload the model checkpoint to GitHub. It is loaded from Hugging Face at app startup.
Do not upload any Hugging Face token or `.streamlit/secrets.toml` file.

The final repository layout should look like:

```text
arabic-whisper-app/
├── streamlit_app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
└── arasr/
    ├── __init__.py
    ├── whisper_utils.py
    ├── features.py
    ├── text.py
    └── manifest.py
```

Your `arasr/` folder may contain additional project modules. Keep the full folder unchanged rather than copying only the files shown above.

## 2. Hugging Face token

Create a **read** token for your own private model repository. Do not use your write token in the deployed public app.

In Streamlit Community Cloud, open the app's Advanced settings / Secrets and add:

```toml
HF_TOKEN = "hf_your_read_token_here"
```

Never commit the token to GitHub. The `.gitignore` in this project excludes the local secrets file.

## 3. Deploy on Streamlit Community Cloud

1. Push the project files and the complete `arasr/` folder to GitHub.
2. Open https://share.streamlit.io/ and connect your GitHub account.
3. Create an app using your repository, branch, and entrypoint `streamlit_app.py`.
4. In Advanced settings, choose Python 3.12 (or another Python version supported by the listed dependencies).
5. Add the `HF_TOKEN` secret shown above.
6. Deploy.

## 4. Important runtime notes

- Community Cloud runs this app on CPU; the app explicitly loads the model onto CPU.
- The checkpoint is large (around 0.9 GB). Model loading can take time and may exceed the memory available on a free shared instance. If the app restarts or reports out-of-memory, the inference workload needs a larger hosting instance or a separate inference service.
- The app caches the loaded model within the running app process to avoid loading it on every interaction.
- Beam width defaults to 5 to match the original demo. Lower it to 1 for faster CPU inference, with a possible change in recognition quality.
- The inference helper transcribes only the first 30 seconds of each audio file.
- Upload formats exposed by the app are WAV, MP3, FLAC, and OGG. Actual decoding support depends on the original `arasr.features.load_audio` implementation and its installed audio backend.
