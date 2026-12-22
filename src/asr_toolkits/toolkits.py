"""Verified catalog of ASR training toolkits, recommender, and U2 chunk mask builder."""

from __future__ import annotations

from typing import Any

import numpy as np

ASR_TOOLKIT_CATALOG: list[dict[str, Any]] = [
    {
        "id": "icefall",
        "name": "Next-gen Kaldi (icefall + k2 + lhotse)",
        "primary_archs": "Zipformer, Pruned RNN-T, CTC/AED",
        "data_layer": "Lhotse CutSet + DynamicBucketingSampler",
        "streaming_native": True,
        "edge_export": "sherpa-onnx (export-onnx.py -> encoder/decoder/joiner)",
        "best_for": "Streaming ASR & Edge (Android, iOS, C++, CPU)",
        "repo": "https://github.com/k2-fsa/icefall",
    },
    {
        "id": "nemo",
        "name": "NVIDIA NeMo (nemo_toolkit[asr])",
        "primary_archs": "FastConformer, Parakeet TDT/RNN-T/CTC, Canary",
        "data_layer": "TarredDataset (WebDataset) / Lhotse + Hydra YAML",
        "streaming_native": True,
        "edge_export": "ONNX / TensorRT / NVIDIA Riva (NIM)",
        "best_for": "Large-scale GPU pretraining & fast server TDT inference",
        "repo": "https://github.com/NVIDIA/NeMo",
    },
    {
        "id": "wenet",
        "name": "WeNet (U2 / U2++)",
        "primary_archs": "Conformer / Squeezeformer U2++ (CTC + Bi-AED)",
        "data_layer": "Shard tar lists + on-the-fly speed/SpecAugment",
        "streaming_native": True,
        "edge_export": "TorchScript / ONNX / C++ runtime",
        "best_for": "Unified streaming + offline attention rescoring in 1 model",
        "repo": "https://github.com/wenet-e2e/wenet",
    },
    {
        "id": "funasr",
        "name": "FunASR (ModelScope / Alibaba)",
        "primary_archs": "Paraformer (CIF NAR), SenseVoice",
        "data_layer": "Kaldi-style wav.scp/text + ModelScope pipelines",
        "streaming_native": True,
        "edge_export": "ONNX / FunASR runtime (VAD + ASR + Punc)",
        "best_for": "Ultra-fast non-autoregressive server ASR & rich audio events",
        "repo": "https://github.com/modelscope/FunASR",
    },
    {
        "id": "hf_transformers",
        "name": "Hugging Face transformers (+ peft)",
        "primary_archs": "Whisper, Wav2Vec2-BERT, MMS, Audio-LLMs",
        "data_layer": "HF Datasets (Arrow / IterableDataset streaming)",
        "streaming_native": False,
        "edge_export": "CTranslate2 / faster-whisper / whisper.cpp / ONNX",
        "best_for": "Rapid fine-tuning / LoRA on pretrained multilingual checkpoints",
        "repo": "https://github.com/huggingface/transformers",
    },
    {
        "id": "espnet",
        "name": "ESPnet",
        "primary_archs": "Conformer, E-Branchformer, OWSM, SpeechLM",
        "data_layer": "Kaldi-style data dir + YAML/shell egs2 recipes",
        "streaming_native": True,
        "edge_export": "espnet_onnx (research-first)",
        "best_for": "Academic benchmarks, multi-task speech (ASR/ST/SE/TTS)",
        "repo": "https://github.com/espnet/espnet",
    },
]


def recommend_asr_toolkit(
    *,
    needs_streaming: bool = False,
    target_edge_device: bool = False,
    finetune_pretrained_only: bool = False,
    large_gpu_cluster: bool = False,
    academic_multitask: bool = False,
) -> dict[str, str]:
    """Select primary and fallback ASR training toolkits based on real constraints."""
    if academic_multitask:
        return {
            "primary": "ESPnet",
            "fallback": "icefall (k2 + lhotse)",
            "reason": "Multi-task speech recipes (ASR/ST/SE/TTS) and reproducible paper baselines.",
        }
    if target_edge_device:
        return {
            "primary": "icefall (k2 + lhotse)",
            "fallback": "WeNet (U2++)",
            "reason": (
                "Zipformer + Pruned RNN-T exports cleanly to sherpa-onnx INT8 for Android/C++."
            ),
        }
    if finetune_pretrained_only and not needs_streaming:
        return {
            "primary": "Hugging Face transformers (+ peft)",
            "fallback": "NVIDIA NeMo (Parakeet fine-tune)",
            "reason": "Minimal boilerplate for LoRA/full fine-tuning of Whisper or Wav2Vec2-BERT.",
        }
    if large_gpu_cluster:
        return {
            "primary": "NVIDIA NeMo (FastConformer-TDT)",
            "fallback": "icefall (k2 + lhotse)",
            "reason": (
                "TarredDataset/Lhotse multi-node scaling + TDT skipping for high server throughput."
            ),
        }
    if needs_streaming:
        return {
            "primary": "icefall (k2 + lhotse)",
            "fallback": "WeNet (U2++)",
            "reason": (
                "Native chunk-streaming Zipformer/U2++ without maintaining separate offline models."
            ),
        }
    return {
        "primary": "NVIDIA NeMo (FastConformer-TDT)",
        "fallback": "FunASR (Paraformer)",
        "reason": "Strong offline accuracy-to-speed ratio on GPU servers.",
    }


def build_u2_chunk_attention_mask(
    num_frames: int = 24,
    chunk_size: int = 4,
    num_left_chunks: int = -1,
) -> np.ndarray:
    """Build WeNet U2 dynamic chunk self-attention mask (True = allowed to attend).

    Yao et al. (2021) / Zhang et al. (2022): frame i in chunk c can attend to all frames
    up to the end of chunk c (and optionally limited to num_left_chunks previous chunks).
    """
    mask = np.zeros((num_frames, num_frames), dtype=bool)
    for i in range(num_frames):
        c = i // chunk_size
        end = min(num_frames, (c + 1) * chunk_size)
        start = 0 if num_left_chunks < 0 else max(0, (c - num_left_chunks) * chunk_size)
        mask[i, start:end] = True
    return mask
