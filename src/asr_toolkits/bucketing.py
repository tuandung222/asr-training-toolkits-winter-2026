"""Dynamic bucketing (Lhotse-style) vs fixed batching padding & VRAM analysis."""

from __future__ import annotations

import numpy as np


def generate_speech_durations(
    n_utts: int = 2000,
    min_sec: float = 0.8,
    max_sec: float = 32.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate realistic heavy-tailed utterance durations (log-normal speech corpus)."""
    rng = np.random.default_rng(seed)
    raw = rng.lognormal(mean=1.45, sigma=0.68, size=n_utts)
    return np.clip(raw, min_sec, max_sec).astype(np.float64)


def simulate_fixed_batching(
    durations: np.ndarray,
    batch_size: int = 32,
    shuffle: bool = True,
    seed: int = 42,
) -> dict[str, float]:
    """Pack utterances into fixed-size batches and measure padding waste & peak batch sec."""
    durs = np.array(durations, dtype=np.float64, copy=True)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(durs)
    real_sec = 0.0
    padded_sec = 0.0
    peak_batch_padded = 0.0
    n_batches = 0
    for i in range(0, len(durs), batch_size):
        chunk = durs[i : i + batch_size]
        if chunk.size == 0:
            continue
        n_batches += 1
        r = float(np.sum(chunk))
        p = float(np.max(chunk) * chunk.size)
        real_sec += r
        padded_sec += p
        peak_batch_padded = max(peak_batch_padded, p)
    waste_pct = (1.0 - real_sec / max(padded_sec, 1e-9)) * 100.0
    return {
        "num_batches": float(n_batches),
        "real_audio_sec": round(real_sec, 1),
        "padded_audio_sec": round(padded_sec, 1),
        "padding_waste_pct": round(waste_pct, 2),
        "peak_batch_padded_sec": round(peak_batch_padded, 1),
    }


def simulate_dynamic_bucketing(
    durations: np.ndarray,
    max_duration_sec: float = 200.0,
    num_buckets: int = 16,
) -> dict[str, float]:
    """Lhotse-style DynamicBucketingSampler: sort into duration buckets, cap padded batch sec."""
    durs = np.sort(np.asarray(durations, dtype=np.float64))
    edges = np.quantile(durs, np.linspace(0.0, 1.0, num_buckets + 1))
    real_sec = 0.0
    padded_sec = 0.0
    peak_batch_padded = 0.0
    n_batches = 0

    for b in range(num_buckets):
        lo = edges[b]
        hi = edges[b + 1]
        if b < num_buckets - 1:
            bucket = durs[(durs >= lo) & (durs < hi)]
        else:
            bucket = durs[(durs >= lo) & (durs <= hi)]
        if bucket.size == 0:
            continue
        cur: list[float] = []
        cur_max = 0.0
        for d in bucket:
            next_max = max(cur_max, float(d))
            if cur and next_max * (len(cur) + 1) > max_duration_sec:
                n_batches += 1
                r = sum(cur)
                p = cur_max * len(cur)
                real_sec += r
                padded_sec += p
                peak_batch_padded = max(peak_batch_padded, p)
                cur = [float(d)]
                cur_max = float(d)
            else:
                cur.append(float(d))
                cur_max = next_max
        if cur:
            n_batches += 1
            r = sum(cur)
            p = cur_max * len(cur)
            real_sec += r
            padded_sec += p
            peak_batch_padded = max(peak_batch_padded, p)

    waste_pct = (1.0 - real_sec / max(padded_sec, 1e-9)) * 100.0
    return {
        "num_batches": float(n_batches),
        "real_audio_sec": round(real_sec, 1),
        "padded_audio_sec": round(padded_sec, 1),
        "padding_waste_pct": round(waste_pct, 2),
        "peak_batch_padded_sec": round(peak_batch_padded, 1),
    }
