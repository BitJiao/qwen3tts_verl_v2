# Seed-TTS pinyin-tone error-rate comparison

All error rates are utterance-level macro averages. Lower is better; Tone3 reward is higher is better.

| Model | Dataset | N | Official WER | Pinyin-PER (no tone) | Tone3-PER | Tone delta | Tone3 reward |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | zh/meta | 2020 | 0.955% | 0.332% | 0.468% | +0.136 pp | 99.532% |
| Base | zh/hard | 400 | 6.532% | 3.245% | 4.264% | +1.019 pp | 95.736% |
| Character-GRPO | zh/meta | 2020 | 0.932% | 0.347% | 0.468% | +0.121 pp | 99.532% |
| Character-GRPO | zh/hard | 400 | 6.921% | 3.719% | 4.770% | +1.051 pp | 95.344% |
| Pinyin-no-tone-GRPO | zh/meta | 2020 | 0.943% | 0.330% | 0.443% | +0.113 pp | 99.557% |
| Pinyin-no-tone-GRPO | zh/hard | 400 | 7.361% | 4.087% | 5.045% | +0.958 pp | 95.199% |
| Pinyin-TONE3-GRPO | zh/meta | 2020 | 0.906% | 0.329% | 0.431% | +0.102 pp | 99.569% |
| Pinyin-TONE3-GRPO | zh/hard | 400 | 5.907% | 3.045% | 3.904% | +0.859 pp | 96.096% |

`Tone3-PER` uses the same `Style.TONE3`, neutral-tone-as-5 conversion and edit distance as the GRPO pinyin reward.
