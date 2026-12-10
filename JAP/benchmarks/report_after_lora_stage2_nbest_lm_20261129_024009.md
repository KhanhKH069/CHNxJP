# Benchmark Report — JAP (after_lora_stage2_nbest_lm)
- **Pipeline:** `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8) + N-Best(b=4) Qwen3-4B LogProb Rescore`
- **Details:** Stage-2 Long-Form Context LoRA (scale=0.8) + Top-4 Acoustic Beams + Qwen3-4B Log-Prob Rescoring (lambda=0.12, zero hallucination)
- **Date:** 2026-11-29T02:40:09

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 3.60% | 4.23% | **3.03%** | **3.03%** | 0.3218 |
| `medium` | 80 | 32.79 | 3.27% | 3.60% | **2.75%** | **2.66%** | 0.3265 |
| `long` | 80 | 125.74 | 4.70% | 4.73% | **4.15%** | **3.63%** | 0.2130 |
| `super_long` | 80 | 754.30 | 10.36% | 9.61% | **10.14%** | **9.48%** | 0.1574 |
| **OVERALL** | **320** | **925.77** | **9.24%** | **8.58%** | **8.95%** | **8.27%** | **0.1732** |
