# Benchmark Report — JAP (after_lora_stage2)
- **Model:** `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)`
- **Date:** 2026-11-29T14:25:33

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 4.01% | 4.56% | **3.44%** | **3.36%** | 0.3106 |
| `medium` | 80 | 32.79 | 3.47% | 3.74% | **2.95%** | **2.80%** | 0.3206 |
| `long` | 80 | 125.74 | 4.62% | 4.55% | **4.06%** | **3.44%** | 0.2053 |
| `super_long` | 80 | 754.30 | 10.40% | 9.62% | **10.16%** | **9.48%** | 0.1482 |
| **OVERALL** | **320** | **925.77** | **9.27%** | **8.57%** | **8.97%** | **8.25%** | **0.1644** |
