"""Exact CTC forward loss, Pruned RNN-T memory math, and TDT frame-skipping simulator."""

from __future__ import annotations

import math

import numpy as np


def ctc_min_required_frames(target_ids: list[int]) -> int:
    """Minimum encoder frames T required for a valid CTC alignment (Graves et al., 2006).

    Consecutive identical tokens require at least one blank frame between them.
    """
    if not target_ids:
        return 0
    repeats = sum(
        1 for a, b in zip(target_ids[:-1], target_ids[1:], strict=True) if int(a) == int(b)
    )
    return len(target_ids) + repeats


def ctc_forward_log_prob(
    log_probs: np.ndarray,
    target_ids: list[int],
    blank_id: int = 0,
) -> float:
    """Compute exact CTC log P(y | x) via log-space forward algorithm (T x V)."""
    lp = np.asarray(log_probs, dtype=np.float64)
    t_steps, vocab = lp.shape
    if any(tok < 0 or tok >= vocab or tok == blank_id for tok in target_ids):
        raise ValueError("Target IDs must be valid non-blank vocabulary indices.")
    if t_steps < ctc_min_required_frames(target_ids):
        return float("-inf")

    # Extended label sequence with blanks: [b, y0, b, y1, b, ..., b]
    ext = [blank_id]
    for tok in target_ids:
        ext.append(int(tok))
        ext.append(blank_id)
    s_len = len(ext)
    neg_inf = -1e30

    alpha = np.full((t_steps, s_len), neg_inf, dtype=np.float64)
    alpha[0, 0] = lp[0, blank_id]
    if s_len > 1:
        alpha[0, 1] = lp[0, ext[1]]

    def _lse(vals: list[float]) -> float:
        m = max(vals)
        if m <= neg_inf / 2:
            return neg_inf
        return m + math.log(sum(math.exp(v - m) for v in vals))

    for t in range(1, t_steps):
        for s in range(s_len):
            cands = [alpha[t - 1, s]]
            if s >= 1:
                cands.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank_id and ext[s] != ext[s - 2]:
                cands.append(alpha[t - 1, s - 2])
            alpha[t, s] = _lse(cands) + lp[t, ext[s]]

    if s_len == 1:
        return float(alpha[t_steps - 1, 0])
    return float(_lse([alpha[t_steps - 1, s_len - 1], alpha[t_steps - 1, s_len - 2]]))


def compare_rnnt_vs_pruned_memory(
    batch_size: int = 32,
    enc_frames: int = 300,
    target_len: int = 80,
    vocab_size: int = 2000,
    s_range: int = 5,
    dtype_bytes: int = 4,
) -> dict[str, float]:
    """Compare 4D joint tensor memory of full RNN-T (B,T,U,V) vs Pruned RNN-T (B,T,S_range,V)."""
    full_elems = batch_size * enc_frames * (target_len + 1) * vocab_size
    pruned_elems = batch_size * enc_frames * s_range * vocab_size
    mib = 1024.0 * 1024.0
    full_mib = full_elems * dtype_bytes / mib
    pruned_mib = pruned_elems * dtype_bytes / mib
    return {
        "full_rnnt_mib": round(full_mib, 2),
        "pruned_rnnt_mib": round(pruned_mib, 2),
        "reduction_ratio": round(full_mib / max(pruned_mib, 1e-9), 2),
        "saved_pct": round((1.0 - pruned_mib / max(full_mib, 1e-9)) * 100.0, 2),
    }


def simulate_tdt_vs_rnnt_decode_steps(
    enc_frames: int = 250,
    num_tokens: int = 35,
    max_duration: int = 4,
    seed: int = 42,
) -> dict[str, float]:
    """Simulate greedy decoding steps for standard RNN-T vs TDT (Xu et al., ICML 2023).

    Standard RNN-T evaluates every frame (T blank emissions + U token emissions).
    TDT predicts duration d in [1..max_duration] to jump over consecutive blank frames.
    """
    rng = np.random.default_rng(seed)
    token_frames = sorted(rng.choice(enc_frames, size=min(num_tokens, enc_frames), replace=False))
    token_set = set(int(f) for f in token_frames)

    rnnt_steps = enc_frames + len(token_set)

    # TDT jumps ahead up to max_duration when no token occurs in the skipped interval
    tdt_steps = 0
    t = 0
    while t < enc_frames:
        tdt_steps += 1
        if t in token_set:
            # Emit token + duration to next token (capped at max_duration)
            next_tok = min((f for f in token_frames if f > t), default=enc_frames)
            jump = max(1, min(max_duration, int(next_tok - t)))
            t += jump
        else:
            next_tok = min((f for f in token_frames if f > t), default=enc_frames)
            jump = max(1, min(max_duration, int(next_tok - t)))
            t += jump

    return {
        "enc_frames": float(enc_frames),
        "num_tokens": float(len(token_set)),
        "rnnt_decoder_steps": float(rnnt_steps),
        "tdt_decoder_steps": float(tdt_steps),
        "step_speedup_x": round(rnnt_steps / max(tdt_steps, 1), 2),
    }
