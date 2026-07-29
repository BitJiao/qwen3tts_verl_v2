# Seed-TTS official WER comparison

Lower is better. Deltas are absolute percentage points relative to the base model.

| Model | zh/meta WER | Delta | en/meta WER | Delta | zh/hard WER | Delta |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0.955% | - | 1.558% | - | 6.532% | - |
| Character-WER GRPO | 0.932% | -0.023 | 1.409% | -0.149 | 6.921% | +0.389 |
| Pinyin GRPO (no tone) | 0.943% | -0.012 | 1.669% | +0.111 | 7.361% | +0.829 |
| Pinyin GRPO (tone3, latest) | 0.906% | -0.049 | 1.625% | +0.067 | 5.907% | -0.625 |

Latest checkpoint: `checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/final`

