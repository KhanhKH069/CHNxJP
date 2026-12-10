# Benchmark Report — JAP (after_lora_t1_nbest_lm)
- **Pipeline:** `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore`
- **Details:** LoRA scale=0.70 merged + VAD 28s/1.5s + Top-4 Acoustic Beams + Qwen3-4B Conditional Log-Prob Rescoring (lambda=0.12, zero hallucination)
- **Date:** 2026-11-27T21:14:40

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 3.78% | 4.36% | **3.21%** | **3.16%** | 0.3079 |
| `medium` | 80 | 32.79 | 3.51% | 3.88% | **2.99%** | **2.94%** | 0.3171 |
| `long` | 80 | 125.74 | 4.52% | 4.55% | **3.97%** | **3.44%** | 0.2044 |
| `super_long` | 80 | 754.30 | 10.51% | 9.76% | **10.27%** | **9.63%** | 0.1621 |
| **OVERALL** | **320** | **925.77** | **9.35%** | **8.68%** | **9.05%** | **8.36%** | **0.1754** |
