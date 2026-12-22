# ASR Training Toolkits (`winter-2026`)

Giáo trình tiếng Việt thực chiến kèm mã nguồn kiểm chứng chạy trên CPU về các bộ công cụ huấn luyện ASR hiện đại (**`icefall/k2/lhotse`**, **NVIDIA NeMo**, **WeNet**, **FunASR**, **Hugging Face `transformers`**, **ESPnet**) — xây dựng theo triết lý **"Speech Processing như bó rau"**: nhặt sạch, cắt khúc đều, chọn đúng nồi đúng lửa, nếm chuẩn trước khi mang ra bàn.

- **Website (GitHub Pages):** https://tuandung222.github.io/asr-training-toolkits-winter-2026/
- **Báo cáo Training Gate tự động:** https://tuandung222.github.io/asr-training-toolkits-winter-2026/reports/latest-training-gate.html
- **Tác giả:** `tuandung222`

## Cấu trúc 8 Module

1. **Bản đồ ASR Training Toolkits & Triết lý "Bó Rau"** — So sánh 6 toolkit theo cấu trúc dữ liệu, hàm loss, streaming và đích triển khai.
2. **Nền tảng mọi Toolkit đều dùng** — Log-Mel Fbank 80-bin, SpecAugment, CTC forward log-prob (`T >= L_min`), Pruned RNN-T và TDT frame-skipping.
3. **Data Layer cho Training quy mô lớn** — `Lhotse` (`CutSet`, `DynamicBucketingSampler`), NeMo `TarredDataset` (WebDataset), HF `IterableDataset` & đo thực tế padding waste.
4. **Next-gen Kaldi (`icefall` + `k2` + `lhotse`)** — Giải phẫu recipe Zipformer + Pruned RNN-T (`train.py`, `export-onnx.py`) và bàn giao thẳng sang `sherpa-onnx`.
5. **NVIDIA NeMo (`nemo_toolkit[asr]`)** — FastConformer, Parakeet TDT/RNN-T/CTC, Hydra YAML config, multi-GPU DDP và export ONNX/Riva.
6. **WeNet (U2/U2++) & FunASR (Paraformer / SenseVoice)** — Dynamic chunk attention mask, rescoring hai chiều, non-autoregressive CIF và lựa chọn thực tế.
7. **Hugging Face `transformers` & ESPnet** — Fine-tune Whisper/Wav2Vec2-BERT (full vs LoRA, lỗi hallucination/timestamp) và đọc recipe `egs2` của ESPnet.
8. **Production Training Playbook & Bàn giao** — Xử lý NaN/OOM/không hội tụ, đánh giá WER/CER tiếng Việt chuẩn NFC, parity check fbank và checklist bàn giao sang `edge-streaming-asr-winter-2026`.

## Chạy nhanh trên máy cá nhân

```bash
uv sync
make lint
make test
make gate
```

## Lưu ý & Tuyên bố miễn trừ (Disclaimer)

> Toàn bộ nội dung trong repository này được tổng hợp và hệ thống hóa từ các tài liệu học thuật (academic papers), mã nguồn mở và tài liệu kỹ thuật công khai của **cộng đồng Open-source Academic**, phục vụ mục đích học tập và nghiên cứu. Dự án này **không thuộc về, không đại diện cho và không liên kết với bất kỳ tổ chức hay doanh nghiệp nào**.
