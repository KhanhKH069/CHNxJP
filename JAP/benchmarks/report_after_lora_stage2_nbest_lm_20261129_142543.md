# Benchmark Report — JAP (after_lora_stage2_nbest_lm)
- **Model:** `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore`
- **Date:** 2026-11-29T14:25:43

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 12.93 | 3.60% | 4.23% | **3.03%** | **3.03%** | 0.3218 |
| `medium` | 80 | 32.79 | 3.27% | 3.60% | **2.75%** | **2.66%** | 0.3265 |
| `long` | 80 | 125.74 | 4.44% | 4.47% | **3.89%** | **3.36%** | 0.2144 |
| `super_long` | 80 | 754.30 | 10.34% | 9.59% | **10.12%** | **9.46%** | 0.1574 |
| **OVERALL** | **320** | **925.77** | **9.19%** | **8.52%** | **8.90%** | **8.21%** | **0.1734** |
