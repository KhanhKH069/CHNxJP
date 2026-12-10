# JAPxCHN — Tổng hợp Benchmark (Raw & ITN Morph-WER / CER)
- **Cập nhật:** 2026-11-29T14:25:43

| Ngôn ngữ | Model | Giai đoạn | Category | Files | Raw MWER | Raw CER | ITN MWER | ITN CER | RTF |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `short` | 80 | 2.90% | 2.36% | 1.05% | 0.45% | 0.2205 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `medium` | 80 | 1.58% | 0.97% | 1.15% | 0.65% | 0.1998 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `long` | 80 | 2.88% | 2.83% | 1.29% | 0.64% | 0.0995 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `super_long` | 80 | 9.40% | 7.10% | 8.20% | 5.89% | 0.0804 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | **`before_base`** | **OVERALL** | **320** | **8.32%** | **6.31%** | **7.10%** | **5.00%** | **0.0885** |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_t1` | `short` | 80 | 2.70% | 2.29% | 0.99% | 0.45% | 0.2348 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_t1` | `medium` | 80 | 1.65% | 0.98% | 1.13% | 0.59% | 0.2346 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_t1` | `long` | 80 | 2.66% | 2.65% | 1.16% | 0.55% | 0.0878 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_t1` | `super_long` | 80 | 8.95% | 6.76% | 7.77% | 5.58% | 0.1462 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf` | **`after_t1`** | **OVERALL** | **320** | **7.92%** | **6.00%** | **6.72%** | **4.73%** | **0.1431** |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)` | `after_t1_t2_ger` | `short` | 80 | 3.84% | 3.47% | 0.92% | 0.49% | 0.5118 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)` | `after_t1_t2_ger` | `medium` | 80 | 3.32% | 3.20% | 1.49% | 0.86% | 0.5172 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)` | `after_t1_t2_ger` | `long` | 80 | 2.12% | 1.81% | 1.14% | 0.64% | 0.2879 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)` | `after_t1_t2_ger` | `super_long` | 80 | 9.30% | 6.98% | 8.46% | 6.24% | 0.2274 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + GER(Qwen3-4B-Instruct-2507)` | **`after_t1_t2_ger`** | **OVERALL** | **320** | **8.22%** | **6.17%** | **7.31%** | **5.30%** | **0.2481** |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)` | `after_t1_t2_phonetic_strict` | `short` | 80 | 2.70% | 2.29% | 0.99% | 0.45% | 0.5128 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)` | `after_t1_t2_phonetic_strict` | `medium` | 80 | 1.58% | 0.96% | 1.06% | 0.57% | 0.5213 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)` | `after_t1_t2_phonetic_strict` | `long` | 80 | 2.63% | 2.64% | 1.12% | 0.54% | 0.3835 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)` | `after_t1_t2_phonetic_strict` | `super_long` | 80 | 8.69% | 6.60% | 7.52% | 5.42% | 0.2384 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Strict (Qwen3-4B)` | **`after_t1_t2_phonetic_strict`** | **OVERALL** | **320** | **7.70%** | **5.87%** | **6.51%** | **4.59%** | **0.2691** |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)` | `after_t1_t2_phonetic_cabin` | `short` | 80 | 2.70% | 2.29% | 0.99% | 0.45% | 0.5128 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)` | `after_t1_t2_phonetic_cabin` | `medium` | 80 | 1.58% | 0.96% | 1.06% | 0.57% | 0.5213 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)` | `after_t1_t2_phonetic_cabin` | `long` | 80 | 2.63% | 2.64% | 1.12% | 0.54% | 0.3835 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)` | `after_t1_t2_phonetic_cabin` | `super_long` | 80 | 8.57% | 6.53% | 7.39% | 5.35% | 0.2384 |
| **CHN** | `Qwen/Qwen3-ASR-1.7B-hf + Phonetic-GER v2 Cabin (Qwen3-4B)` | **`after_t1_t2_phonetic_cabin`** | **OVERALL** | **320** | **7.59%** | **5.81%** | **6.40%** | **4.53%** | **0.2691** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `short` | 80 | 5.72% | 4.97% | 3.67% | 2.88% | 0.2846 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `medium` | 80 | 5.14% | 4.33% | 4.27% | 3.17% | 0.2355 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `long` | 80 | 6.18% | 5.28% | 5.20% | 3.98% | 0.1205 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `before_base` | `super_long` | 80 | 13.13% | 11.95% | 12.58% | 11.55% | 0.0825 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | **`before_base`** | **OVERALL** | **320** | **11.79%** | **10.57%** | **11.14%** | **9.99%** | **0.0959** |
| **JAP** | `kotoba-tech/kotoba-whisper-v2.0` | `before_kotoba_archived` | `short` | 80 | 6.46% | 5.71% | 5.83% | 4.52% | 0.0476 |
| **JAP** | `kotoba-tech/kotoba-whisper-v2.0` | `before_kotoba_archived` | `medium` | 80 | 7.46% | 6.07% | 6.96% | 5.24% | 0.0428 |
| **JAP** | `kotoba-tech/kotoba-whisper-v2.0` | `before_kotoba_archived` | `long` | 80 | 9.52% | 7.84% | 9.06% | 6.98% | 0.0294 |
| **JAP** | `kotoba-tech/kotoba-whisper-v2.0` | `before_kotoba_archived` | `super_long` | 80 | 14.62% | 13.50% | 14.42% | 13.39% | 0.0257 |
| **JAP** | `kotoba-tech/kotoba-whisper-v2.0` | **`before_kotoba_archived`** | **OVERALL** | **320** | **13.55%** | **12.26%** | **13.30%** | **12.01%** | **0.0271** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora` | `short` | 80 | 5.12% | 5.43% | 4.50% | 4.24% | 0.4935 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora` | `medium` | 80 | 4.36% | 4.62% | 3.83% | 3.68% | 0.4015 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora` | `long` | 80 | 5.88% | 5.96% | 5.33% | 4.88% | 0.2060 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora` | `super_long` | 80 | 11.56% | 10.69% | 11.34% | 10.57% | 0.1365 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | **`after_lora`** | **OVERALL** | **320** | **10.43%** | **9.68%** | **10.15%** | **9.37%** | **0.1603** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora_t1` | `short` | 80 | 4.66% | 4.99% | 4.08% | 3.80% | 0.2943 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora_t1` | `medium` | 80 | 3.71% | 3.97% | 3.19% | 3.03% | 0.3057 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora_t1` | `long` | 80 | 4.93% | 4.80% | 4.39% | 3.71% | 0.1113 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | `after_lora_t1` | `super_long` | 80 | 10.74% | 9.90% | 10.51% | 9.76% | 0.0853 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf` | **`after_lora_t1`** | **OVERALL** | **320** | **9.61%** | **8.84%** | **9.31%** | **8.53%** | **0.0995** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_t1_nbest_lm` | `short` | 80 | 3.78% | 4.36% | 3.21% | 3.16% | 0.3079 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_t1_nbest_lm` | `medium` | 80 | 3.51% | 3.88% | 2.99% | 2.94% | 0.3171 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_t1_nbest_lm` | `long` | 80 | 4.52% | 4.55% | 3.97% | 3.44% | 0.2044 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_t1_nbest_lm` | `super_long` | 80 | 10.51% | 9.76% | 10.27% | 9.63% | 0.1621 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (LoRA 0.70) + N-Best(b=4) Qwen3-4B LogProb Rescore` | **`after_lora_t1_nbest_lm`** | **OVERALL** | **320** | **9.35%** | **8.68%** | **9.05%** | **8.36%** | **0.1754** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)` | `after_lora_stage2` | `short` | 80 | 4.01% | 4.56% | 3.44% | 3.36% | 0.3106 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)` | `after_lora_stage2` | `medium` | 80 | 3.47% | 3.74% | 2.95% | 2.80% | 0.3206 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)` | `after_lora_stage2` | `long` | 80 | 4.62% | 4.55% | 4.06% | 3.44% | 0.2053 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)` | `after_lora_stage2` | `super_long` | 80 | 10.40% | 9.62% | 10.16% | 9.48% | 0.1482 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 Context LoRA s=0.8, b=4 + Loop/EOS Guard + Phonetic Stitch)` | **`after_lora_stage2`** | **OVERALL** | **320** | **9.27%** | **8.57%** | **8.97%** | **8.25%** | **0.1644** |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_stage2_nbest_lm` | `short` | 80 | 3.60% | 4.23% | 3.03% | 3.03% | 0.3218 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_stage2_nbest_lm` | `medium` | 80 | 3.27% | 3.60% | 2.75% | 2.66% | 0.3265 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_stage2_nbest_lm` | `long` | 80 | 4.44% | 4.47% | 3.89% | 3.36% | 0.2144 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore` | `after_lora_stage2_nbest_lm` | `super_long` | 80 | 10.34% | 9.59% | 10.12% | 9.46% | 0.1574 |
| **JAP** | `Qwen/Qwen3-ASR-1.7B-hf (Stage-2 LoRA s=0.8 + Guard/Stitch) + N-Best(b=4) Qwen3-4B LogProb Rescore` | **`after_lora_stage2_nbest_lm`** | **OVERALL** | **320** | **9.19%** | **8.52%** | **8.90%** | **8.21%** | **0.1734** |
