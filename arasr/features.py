"""Audio loading, 80-dim log-Mel features with per-utterance CMVN, speed perturbation, SpecAugment."""
import math
import random

import numpy as np
import torch
import torch.nn.functional as F

SR = 16000


def load_audio(path, sr=SR):
    """Read an audio file (wav/flac/mp3/ogg via libsndfile), mix to mono, resample to `sr`."""
    import soundfile as sf
    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if file_sr != sr:
        from scipy.signal import resample_poly
        g = math.gcd(int(file_sr), int(sr))
        wav = resample_poly(wav, sr // g, int(file_sr) // g).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(wav))


def speed_perturb(wav, factor):
    """Change speed (and pitch) by `factor` (>1 = faster) with linear interpolation."""
    if abs(factor - 1.0) < 1e-6:
        return wav
    n = max(int(round(wav.numel() / factor)), 1)
    return F.interpolate(wav[None, None], size=n, mode="linear", align_corners=False)[0, 0]


def _mel_filterbank(n_mels, n_fft, sr, fmin=20.0, fmax=None):
    fmax = fmax or sr / 2
    hz2mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = torch.tensor([mel2hz(hz2mel(fmin) + i * (hz2mel(fmax) - hz2mel(fmin)) / (n_mels + 1))
                        for i in range(n_mels + 2)])
    bins = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(n_mels):
        l, c, r = pts[m], pts[m + 1], pts[m + 2]
        up, down = (bins - l) / (c - l), (r - bins) / (r - c)
        fb[m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class Fbank:
    """25 ms Hann window, 10 ms hop, 80 log-Mel bins, per-utterance mean/variance normalisation."""

    def __init__(self, n_mels=80, sr=SR, win_ms=25, hop_ms=10):
        self.n_fft = int(sr * win_ms / 1000)
        self.hop = int(sr * hop_ms / 1000)
        self.window = torch.hann_window(self.n_fft)
        self.fb = _mel_filterbank(n_mels, self.n_fft, sr)

    def __call__(self, wav):
        if wav.numel() < self.n_fft:
            wav = F.pad(wav, (0, self.n_fft - wav.numel()))
        spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, return_complex=True).abs() ** 2
        mel = torch.log(torch.clamp(self.fb @ spec, min=1e-10)).T  # (T, n_mels)
        return (mel - mel.mean(0, keepdim=True)) / (mel.std(0, keepdim=True) + 1e-5)


def spec_augment(feats, freq_masks=2, max_freq=27, time_masks=2, max_time=40):
    """SpecAugment (frequency and time masking), applied to a (T, F) tensor; masked cells set to 0."""
    feats = feats.clone()
    T, Fq = feats.shape
    for _ in range(freq_masks):
        w = random.randint(0, min(max_freq, Fq))
        f0 = random.randint(0, max(Fq - w, 0))
        feats[:, f0:f0 + w] = 0.0
    for _ in range(time_masks):
        w = random.randint(0, min(max_time, max(T // 5, 1)))
        t0 = random.randint(0, max(T - w, 0))
        feats[t0:t0 + w] = 0.0
    return feats
