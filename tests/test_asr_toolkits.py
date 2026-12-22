"""Unit tests for core ASR training toolkit math, bucketing, masks, and evaluation."""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np

from asr_toolkits.bucketing import (
    generate_speech_durations,
    simulate_dynamic_bucketing,
    simulate_fixed_batching,
)
from asr_toolkits.evaluation import compute_wer_cer, run_training_gate
from asr_toolkits.features import apply_specaugment, check_fbank_parity, compute_log_mel_fbank
from asr_toolkits.losses import (
    compare_rnnt_vs_pruned_memory,
    ctc_forward_log_prob,
    ctc_min_required_frames,
    simulate_tdt_vs_rnnt_decode_steps,
)
from asr_toolkits.toolkits import (
    ASR_TOOLKIT_CATALOG,
    build_u2_chunk_attention_mask,
    recommend_asr_toolkit,
)


def test_log_mel_fbank_specaugment_and_parity() -> None:
    rng = np.random.default_rng(0)
    wave = rng.normal(0.0, 0.2, size=16000).astype(np.float32)
    fb = compute_log_mel_fbank(wave, sample_rate=16000)
    assert fb.shape == (98, 80)
    aug, meta = apply_specaugment(fb, seed=7)
    assert aug.shape == fb.shape
    assert meta["masked_pct"] > 0.0
    parity = check_fbank_parity(fb, fb.copy())
    assert parity["passed"] is True and parity["max_abs_diff"] == 0.0


def test_ctc_forward_alignment_and_pruned_rnnt_and_tdt() -> None:
    assert ctc_min_required_frames([1, 2, 2, 3]) == 5
    assert ctc_min_required_frames([1, 2, 3]) == 3

    rng = np.random.default_rng(1)
    logits = rng.normal(0.0, 1.0, size=(10, 5))
    lp = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
    val = ctc_forward_log_prob(lp, [1, 2, 2, 3])
    assert math.isfinite(val) and val < 0.0
    assert ctc_forward_log_prob(lp[:4], [1, 2, 2, 3]) == float("-inf")

    mem = compare_rnnt_vs_pruned_memory(batch_size=32, enc_frames=300, target_len=80, s_range=5)
    assert mem["reduction_ratio"] > 15.0
    assert mem["pruned_rnnt_mib"] < mem["full_rnnt_mib"]

    tdt = simulate_tdt_vs_rnnt_decode_steps(enc_frames=250, num_tokens=35, max_duration=4)
    assert tdt["step_speedup_x"] > 2.0


def test_dynamic_bucketing_reduces_padding_waste() -> None:
    durs = generate_speech_durations(n_utts=1200, seed=42)
    fixed = simulate_fixed_batching(durs, batch_size=32, seed=42)
    dyn = simulate_dynamic_bucketing(durs, max_duration_sec=200.0, num_buckets=16)
    assert dyn["padding_waste_pct"] < fixed["padding_waste_pct"] / 2.0
    assert dyn["peak_batch_padded_sec"] <= 200.0


def test_toolkits_recommender_and_u2_mask() -> None:
    assert len(ASR_TOOLKIT_CATALOG) == 6
    assert "icefall" in recommend_asr_toolkit(target_edge_device=True)["primary"]
    assert "NeMo" in recommend_asr_toolkit(large_gpu_cluster=True)["primary"]
    assert "Hugging Face" in recommend_asr_toolkit(finetune_pretrained_only=True)["primary"]
    assert recommend_asr_toolkit(academic_multitask=True)["primary"] == "ESPnet"

    mask = build_u2_chunk_attention_mask(num_frames=12, chunk_size=4, num_left_chunks=1)
    assert mask.shape == (12, 12)
    # Frame 4 (chunk 1) can attend to chunks 0..1 (frames 0..7) but NOT chunk 2 (frames 8..11)
    assert bool(mask[4, 0]) is True and bool(mask[4, 7]) is True and bool(mask[4, 8]) is False
    # Frame 8 (chunk 2) with left_chunks=1 attends to chunks 1..2 (frames 4..11), NOT chunk 0
    assert bool(mask[8, 3]) is False and bool(mask[8, 4]) is True and bool(mask[8, 11]) is True


def test_vietnamese_nfc_wer_and_training_gate(tmp_path: Path) -> None:
    ref = ["hôm nay trời đẹp quá"]
    hyp_nfd = [unicodedata.normalize("NFD", ref[0])]
    assert compute_wer_cer(ref, hyp_nfd, normalize_nfc=True)["wer_pct"] == 0.0
    assert compute_wer_cer(ref, hyp_nfd, normalize_nfc=False)["wer_pct"] > 50.0

    rep_path = tmp_path / "gate.qmd"
    rep = run_training_gate(report_md=rep_path)
    assert rep.gate_passed is True
    assert rep_path.is_file()
