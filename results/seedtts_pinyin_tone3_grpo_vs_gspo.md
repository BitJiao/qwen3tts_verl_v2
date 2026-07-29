# Seed-TTS pinyin-tone error-rate comparison

All error rates are utterance-level macro averages. Lower is better; Tone3 reward is higher is better.

| Model | Dataset | N | Official WER | Pinyin-PER (no tone) | Tone3-PER | Tone delta | Tone3 reward |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | zh/meta | 2020 | 0.955% | 0.332% | 0.468% | +0.136 pp | 99.532% |
| Base | zh/hard | 400 | 6.532% | 3.245% | 4.264% | +1.019 pp | 95.736% |
| GRPO-TONE3 | zh/meta | 2020 | 0.906% | 0.329% | 0.431% | +0.102 pp | 99.569% |
| GRPO-TONE3 | zh/hard | 400 | 5.907% | 3.045% | 3.904% | +0.859 pp | 96.096% |
| GSPO-TONE3 | zh/meta | 2020 | 1.046% | 0.402% | 0.531% | +0.128 pp | 99.469% |
| GSPO-TONE3 | zh/hard | 400 | 6.223% | 3.211% | 4.135% | +0.924 pp | 95.865% |

`Tone3-PER` uses the same `Style.TONE3`, neutral-tone-as-5 conversion and edit distance as the GRPO pinyin reward.
