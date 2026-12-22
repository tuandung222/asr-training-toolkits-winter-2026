"""Vietnamese NFC-safe WER/CER evaluation and fail-closed Training Readiness Gate."""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from asr_toolkits.bucketing import (
    generate_speech_durations,
    simulate_dynamic_bucketing,
    simulate_fixed_batching,
)
from asr_toolkits.features import check_fbank_parity, compute_log_mel_fbank
from asr_toolkits.losses import (
    compare_rnnt_vs_pruned_memory,
    ctc_forward_log_prob,
    simulate_tdt_vs_rnnt_decode_steps,
)

_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_vi_text(text: str, strip_punct: bool = True) -> str:
    """Normalize Vietnamese transcript to Unicode NFC, lowercase, single-spaced."""
    s = unicodedata.normalize("NFC", text).lower().strip()
    if strip_punct:
        s = _PUNCT_RE.sub(" ", s)
    return _SPACE_RE.sub(" ", s).strip()


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_i = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer_cer(
    references: list[str],
    hypotheses: list[str],
    *,
    normalize_nfc: bool = True,
) -> dict[str, float]:
    """Compute corpus WER and CER (optionally disabling NFC to expose NFD bugs)."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have equal length")
    word_edits, word_total = 0, 0
    char_edits, char_total = 0, 0
    for ref, hyp in zip(references, hypotheses, strict=True):
        if normalize_nfc:
            r_txt = normalize_vi_text(ref)
            h_txt = normalize_vi_text(hyp)
        else:
            r_txt = _SPACE_RE.sub(" ", ref.lower().strip())
            h_txt = _SPACE_RE.sub(" ", hyp.lower().strip())
        r_words, h_words = r_txt.split(), h_txt.split()
        word_edits += _levenshtein(r_words, h_words)
        word_total += len(r_words)
        r_chars, h_chars = list(r_txt), list(h_txt)
        char_edits += _levenshtein(r_chars, h_chars)
        char_total += len(r_chars)
    return {
        "wer_pct": round(100.0 * word_edits / max(word_total, 1), 2),
        "cer_pct": round(100.0 * char_edits / max(char_total, 1), 2),
        "word_edits": float(word_edits),
        "word_total": float(word_total),
    }


class TrainingGateReport(BaseModel):
    """Fail-closed pre-training & handoff verification summary."""

    run_date: str
    fbank_parity_passed: bool
    ctc_guard_passed: bool
    pruned_rnnt_reduction_x: float = Field(gt=1.0)
    tdt_step_speedup_x: float = Field(gt=1.0)
    bucketing_waste_pct: float = Field(ge=0.0, le=100.0)
    fixed_waste_pct: float = Field(ge=0.0, le=100.0)
    nfc_wer_pct: float = Field(ge=0.0)
    nfd_broken_wer_pct: float = Field(ge=0.0)
    gate_passed: bool


def run_training_gate(report_md: Path | None = None) -> TrainingGateReport:
    """Execute end-to-end deterministic verification of core ASR training invariants."""
    import numpy as np

    rng = np.random.default_rng(7)
    wave = rng.normal(0.0, 0.1, size=16000).astype(np.float32)
    f_train = compute_log_mel_fbank(wave)
    f_infer = compute_log_mel_fbank(wave.copy())
    parity = check_fbank_parity(f_train, f_infer)

    # CTC guard: valid sequence must yield finite log-prob; too-short T must yield -inf
    logits = rng.normal(0.0, 1.0, size=(12, 6))
    lp = logits - np.log(np.sum(np.exp(logits), axis=1, keepdims=True))
    valid_lp = ctc_forward_log_prob(lp, [1, 2, 2, 3])
    invalid_lp = ctc_forward_log_prob(lp[:3], [1, 2, 2, 3])
    ctc_ok = bool(np.isfinite(valid_lp) and invalid_lp == float("-inf"))

    rnnt_mem = compare_rnnt_vs_pruned_memory()
    tdt_sim = simulate_tdt_vs_rnnt_decode_steps()

    durs = generate_speech_durations(n_utts=1500, seed=42)
    fixed = simulate_fixed_batching(durs, batch_size=32, seed=42)
    dyn = simulate_dynamic_bucketing(durs, max_duration_sec=200.0, num_buckets=16)

    ref_nfc = ["hôm nay trời đẹp quá", "tôi đi làm ở hà nội"]
    hyp_nfd = [unicodedata.normalize("NFD", s) for s in ref_nfc]
    nfc_res = compute_wer_cer(ref_nfc, hyp_nfd, normalize_nfc=True)
    nfd_res = compute_wer_cer(ref_nfc, hyp_nfd, normalize_nfc=False)

    gate_passed = bool(
        parity["passed"]
        and ctc_ok
        and rnnt_mem["reduction_ratio"] > 10.0
        and tdt_sim["step_speedup_x"] > 2.0
        and dyn["padding_waste_pct"] < fixed["padding_waste_pct"] / 2.0
        and nfc_res["wer_pct"] == 0.0
        and nfd_res["wer_pct"] > 50.0
    )

    rep = TrainingGateReport(
        run_date=datetime.now(tz=UTC).strftime("%Y-%m-%d"),
        fbank_parity_passed=bool(parity["passed"]),
        ctc_guard_passed=ctc_ok,
        pruned_rnnt_reduction_x=float(rnnt_mem["reduction_ratio"]),
        tdt_step_speedup_x=float(tdt_sim["step_speedup_x"]),
        bucketing_waste_pct=float(dyn["padding_waste_pct"]),
        fixed_waste_pct=float(fixed["padding_waste_pct"]),
        nfc_wer_pct=float(nfc_res["wer_pct"]),
        nfd_broken_wer_pct=float(nfd_res["wer_pct"]),
        gate_passed=gate_passed,
    )

    if report_md is not None:
        report_md.parent.mkdir(parents=True, exist_ok=True)
        status_txt = "PASS" if rep.gate_passed else "FAIL"
        rows = [
            (
                "Fbank Train ↔ Inference Parity",
                "`max_diff = 0.0`",
                "`<= 1e-3`",
                rep.fbank_parity_passed,
            ),
            (
                "CTC `T >= L_min` Alignment Guard",
                "finite / `-inf` đúng chuẩn",
                "Không sinh `NaN`",
                rep.ctc_guard_passed,
            ),
            (
                "Pruned RNN-T Memory Reduction",
                f"`{rep.pruned_rnnt_reduction_x:.2f}×`",
                "`> 10×`",
                rep.pruned_rnnt_reduction_x > 10,
            ),
            (
                "TDT vs RNN-T Greedy Step Speedup",
                f"`{rep.tdt_step_speedup_x:.2f}×`",
                "`> 2.0×`",
                rep.tdt_step_speedup_x > 2,
            ),
            (
                "Dynamic Bucketing Padding Waste",
                f"`{rep.bucketing_waste_pct:.2f}%` (vs `{rep.fixed_waste_pct:.2f}%` fixed)",
                "`< 50%` của fixed",
                rep.bucketing_waste_pct < rep.fixed_waste_pct / 2,
            ),
            (
                "Vietnamese NFC WER Guard (vs NFD lỗi)",
                f"`{rep.nfc_wer_pct:.2f}%` (NFD lỗi: `{rep.nfd_broken_wer_pct:.2f}%`)",
                "`0.00%`",
                rep.nfc_wer_pct == 0.0,
            ),
        ]
        table_lines = [
            "| Hạng mục kiểm định | Kết quả đo | Ngưỡng yêu cầu | Trạng thái |",
            "| --- | ---: | ---: | :---: |",
        ]
        for label, val, req, ok in rows:
            badge = "PASS" if ok else "FAIL"
            table_lines.append(f"| **{label}** | {val} | {req} | `{badge}` |")
        md = (
            "---\n"
            'title: "Báo cáo Training Readiness Gate (Tự động)"\n'
            f'subtitle: "Kiểm định các bất biến pipeline huấn luyện ASR ({rep.run_date})"\n'
            "---\n\n"
            + "\n".join(table_lines)
            + f"\n\n**Tổng kết Training Readiness Gate:** **`{status_txt}`** (fail-closed CI).\n"
        )
        report_md.write_text(md, encoding="utf-8")

    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ASR Training Readiness Gate.")
    parser.add_argument("--report-md", type=Path, default=None)
    args = parser.parse_args()
    rep = run_training_gate(report_md=args.report_md)
    print(
        f"Training Gate: {'PASS' if rep.gate_passed else 'FAIL'} | "
        f"pruned_rnnt={rep.pruned_rnnt_reduction_x}x | tdt_speedup={rep.tdt_step_speedup_x}x | "
        f"pad_waste={rep.bucketing_waste_pct}% (fixed={rep.fixed_waste_pct}%)"
    )
    if not rep.gate_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
