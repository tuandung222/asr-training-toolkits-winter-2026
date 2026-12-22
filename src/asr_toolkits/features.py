"""Audio feature extraction (80-bin Log-Mel Fbank) and SpecAugment on CPU."""

from __future__ import annotations

import numpy as np


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    f_min: float = 20.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Construct a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    hi = float(f_max) if f_max is not None else float(sample_rate) / 2.0
    mels = np.linspace(_hz_to_mel(np.array([f_min]))[0], _hz_to_mel(np.array([hi]))[0], n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sample_rate).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(center, n_freqs)):
            fb[m - 1, k] = (k - left) / float(center - left)
        for k in range(max(0, center), min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / float(right - center)
    return fb


def compute_log_mel_fbank(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    n_fft: int = 512,
    n_mels: int = 80,
    preemphasis: float = 0.97,
) -> np.ndarray:
    """Compute Kaldi-style Log-Mel filterbank features of shape (T, n_mels)."""
    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return np.zeros((0, n_mels), dtype=np.float32)
    if preemphasis > 0.0:
        x = np.concatenate([x[:1], x[1:] - preemphasis * x[:-1]])
    frame_len = int(round(sample_rate * frame_ms / 1000.0))
    hop_len = int(round(sample_rate * hop_ms / 1000.0))
    if x.size < frame_len:
        x = np.pad(x, (0, frame_len - x.size))
    n_frames = 1 + (x.size - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(frame_len).astype(np.float32)[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_energy = np.maximum(power @ fb.T, 1e-10)
    return np.log(mel_energy).astype(np.float32)


def apply_specaugment(
    fbank: np.ndarray,
    *,
    num_freq_masks: int = 2,
    max_freq_width: int = 12,
    num_time_masks: int = 2,
    max_time_width: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply SpecAugment (Park et al., 2019) frequency and time masking."""
    rng = np.random.default_rng(seed)
    out = np.array(fbank, dtype=np.float32, copy=True)
    t_steps, n_mels = out.shape
    mask = np.zeros_like(out, dtype=bool)
    fill_val = float(np.mean(out)) if out.size else 0.0

    for _ in range(num_freq_masks):
        width = int(rng.integers(1, min(max_freq_width, n_mels) + 1))
        f0 = int(rng.integers(0, max(1, n_mels - width + 1)))
        mask[:, f0 : f0 + width] = True

    for _ in range(num_time_masks):
        if t_steps < 2:
            break
        width = int(rng.integers(1, min(max_time_width, max(1, t_steps // 3)) + 1))
        t0 = int(rng.integers(0, max(1, t_steps - width + 1)))
        mask[t0 : t0 + width, :] = True

    out[mask] = fill_val
    masked_pct = float(mask.mean() * 100.0) if mask.size else 0.0
    return out, {
        "frames": float(t_steps),
        "mels": float(n_mels),
        "masked_pct": round(masked_pct, 2),
    }


def check_fbank_parity(
    train_fbank: np.ndarray,
    infer_fbank: np.ndarray,
    max_abs_tol: float = 1e-3,
) -> dict[str, float | bool]:
    """Compare training-time and inference-time Fbank tensors to catch feature mismatch."""
    if train_fbank.shape != infer_fbank.shape:
        return {
            "shape_match": False,
            "max_abs_diff": float("inf"),
            "mean_abs_diff": float("inf"),
            "passed": False,
        }
    diff = np.abs(train_fbank.astype(np.float64) - infer_fbank.astype(np.float64))
    max_diff = float(np.max(diff)) if diff.size else 0.0
    mean_diff = float(np.mean(diff)) if diff.size else 0.0
    return {
        "shape_match": True,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "passed": max_diff <= max_abs_tol,
    }
