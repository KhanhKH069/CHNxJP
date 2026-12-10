# Benchmark Report — CHN (after_t1_t2_phonetic_cabin)
- **Pipeline:** `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)`
- **Details:** VAD 28s/1.5s + beam=2 + Global Glossary + pypinyin Span-Level Cherry-Picker (homophones + spoken fillers on super_long)
- **Date:** 2026-11-27T18:49:01

| Category | Files | Audio (min) | Raw Morph-WER | Raw CER | ITN Morph-WER | ITN CER | RTF (Total) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `short` | 80 | 11.26 | 2.70% | 2.29% | **0.99%** | **0.45%** | 0.5128 |
| `medium` | 80 | 30.47 | 1.58% | 0.96% | **1.06%** | **0.57%** | 0.5213 |
| `long` | 80 | 112.11 | 2.63% | 2.64% | **1.12%** | **0.54%** | 0.3835 |
| `super_long` | 80 | 757.91 | 8.57% | 6.53% | **7.39%** | **5.35%** | 0.2384 |
| **OVERALL** | **320** | **911.75** | **7.59%** | **5.81%** | **6.40%** | **4.53%** | **0.2691** |
