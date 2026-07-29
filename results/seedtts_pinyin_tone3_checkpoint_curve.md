# Seed-TTS pinyin-tone error-rate comparison

All error rates are utterance-level macro averages. Lower is better; Tone3 reward is higher is better.

| Model | Dataset | N | Official WER | Pinyin-PER (no tone) | Tone3-PER | Tone delta | Tone3 reward |
|---|---|---:|---:|---:|---:|---:|---:|
| Base | zh/meta | 2020 | 0.955% | 0.332% | 0.468% | +0.136 pp | 99.532% |
| Base | zh/hard | 400 | 6.532% | 3.245% | 4.264% | +1.019 pp | 95.736% |
| step-200 | zh/meta | 2020 | 0.964% | 0.368% | 0.486% | +0.118 pp | 99.514% |
| step-200 | zh/hard | 400 | 6.217% | 3.138% | 4.086% | +0.948 pp | 95.914% |
| step-400 | zh/meta | 2020 | 1.033% | 0.412% | 0.553% | +0.141 pp | 99.447% |
| step-400 | zh/hard | 400 | 6.470% | 3.292% | 4.157% | +0.865 pp | 95.843% |
| step-600 | zh/meta | 2020 | 0.927% | 0.321% | 0.447% | +0.127 pp | 99.553% |
| step-600 | zh/hard | 400 | 6.833% | 3.878% | 4.804% | +0.927 pp | 95.622% |
| step-800 | zh/meta | 2020 | 0.940% | 0.319% | 0.454% | +0.134 pp | 99.546% |
| step-800 | zh/hard | 400 | 6.351% | 3.238% | 4.099% | +0.860 pp | 95.901% |
| step-1000 | zh/meta | 2020 | 0.906% | 0.329% | 0.431% | +0.102 pp | 99.569% |
| step-1000 | zh/hard | 400 | 5.907% | 3.045% | 3.904% | +0.859 pp | 96.096% |

`Tone3-PER` uses the same `Style.TONE3`, neutral-tone-as-5 conversion and edit distance as the GRPO pinyin reward.
