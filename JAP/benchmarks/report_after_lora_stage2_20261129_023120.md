# Benchmark Report — JAP (after_lora_stage2)
- **Pipeline:** `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Long-Form Context LoRA s=0.8, b=4)`
- **Details:** Stage-2 LoRA trained on 300 real 7-10m talks (51.2h) merged at scale=0.8 + VAD 28s/1.5s + beam=4 (pure ASR, zero LLM)
- **Date:** 2026-11-29T02:31:20

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 4.01% | 4.56% | **3.44%** | **3.36%** | 0.3106 |
| `medium` | 80 | 32.79 | 3.47% | 3.74% | **2.95%** | **2.80%** | 0.3206 |
| `long` | 80 | 125.74 | 4.88% | 4.82% | **4.33%** | **3.70%** | 0.2039 |
| `super_long` | 80 | 754.30 | 10.43% | 9.64% | **10.19%** | **9.50%** | 0.1482 |
| **OVERALL** | **320** | **925.77** | **9.33%** | **8.63%** | **9.03%** | **8.30%** | **0.1642** |
