"""Helpers for fine-tuning / evaluating Hugging Face Whisper on the same JSONL manifests as the rest of the project."""
import torch
from torch.utils.data import Dataset

from .manifest import read_manifest
from .features import load_audio
from .text import normalize

LANG, TASK = "arabic", "transcribe"
MAX_SECONDS = 30.0  # Whisper's input window


def load_whisper(path_or_id, device):
    """Load processor + model from a Hugging Face id (e.g. openai/whisper-small) or a local fine-tuned folder."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(path_or_id, language=LANG, task=TASK)
    model = WhisperForConditionalGeneration.from_pretrained(path_or_id)
    model.config.forced_decoder_ids = None
    model.generation_config.forced_decoder_ids = None
    return proc, model.to(device)


class WhisperManifestDataset(Dataset):
    def __init__(self, manifest, proc, limit=None, max_chars=400):
        self.proc, self.items = proc, []
        for it in read_manifest(manifest):
            text = normalize(it["text"])
            if not text or len(text) > max_chars or float(it.get("duration", 0.0)) > MAX_SECONDS:
                continue
            self.items.append({**it, "text": text})
            if limit and len(self.items) >= limit:
                break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        wav = load_audio(it["audio"]).numpy()
        feats = self.proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features[0]
        return {"idx": i, "feats": feats, "labels": self.proc.tokenizer(it["text"]).input_ids}


def make_collate(decoder_start_id):
    def collate(samples):
        feats = torch.stack([s["feats"] for s in samples])
        n = max(len(s["labels"]) for s in samples)
        labels = torch.full((len(samples), n), -100, dtype=torch.long)
        for i, s in enumerate(samples):
            labels[i, :len(s["labels"])] = torch.tensor(s["labels"])
        if (labels[:, 0] == decoder_start_id).all():  # the model prepends this token itself
            labels = labels[:, 1:]
        return {"feats": feats, "labels": labels, "idx": [s["idx"] for s in samples]}
    return collate


@torch.no_grad()
def transcribe_feats(model, proc, feats, device, beams=1, fp16=False):
    """feats: (B, 80, 3000) log-Mel tensor -> list of normalised transcripts."""
    model.eval()
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
        ids = model.generate(feats.to(device), language="ar", task="transcribe", num_beams=beams,
                             max_new_tokens=225, use_cache=True)
    return [normalize(t) for t in proc.batch_decode(ids, skip_special_tokens=True)]


def transcribe_file(model, proc, path, device, beams=5, fp16=False):
    wav = load_audio(path).numpy()[: int(MAX_SECONDS * 16000)]  # first 30 s only
    feats = proc.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features
    return transcribe_feats(model, proc, feats, device, beams, fp16)[0]
