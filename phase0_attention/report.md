# Phase 0 report

Status: **calibration complete; locked test and manual labels pending**.

## Architecture and capture

- Main Talker: 28 layers, 16 query heads/layer, 8 KV heads, GQA, 448 query heads total.
- Scan path: non-streaming ICL, eager post-softmax attention, query=target audio and key=target text.
- A passive-hook parity smoke generated identical codec tokens with and without hooks.
- Exact zero-based half-open sequence spans are persisted for every sample.
- Ten tests cover boundaries, paper DP/CMask, sufficient-stat equivalence, AUROC direction,
  paper alignment cost, and structural-reward ordering.

## Faithful AEAM sweeping

The paper criterion was evaluated on 16 deterministic Seed-TTS **ground-truth** text-speech
pairs using teacher-forced target codec tokens. All 28 layers and all heads were scanned. The
Qwen3 forced alignments had minimum/mean duration coverage 90.8%/95.4% and minimum/mean unique
token-time ratio 90.9%/93.6%. All 7,168 head/sample records had a valid paper alignment cost.

Dev thresholds were locked to paper `tau=1`, minimum mean target-text mass `0.1`, and top-K=3.
Bootstrap used 2,000 resamples with seed 20260727.

| Rank | Head | Paper cost mean [95% CI] | Text mass mean [95% CI] | Monotonic violation mean [95% CI] | Per-sample paper pass |
|---:|---|---|---|---|---:|
| 1 | L3H0 | 0.322 [0.295, 0.350] | 0.703 [0.664, 0.740] | 0.0045 [0.0009, 0.0087] | 16/16 |
| 2 | L3H1 | 0.356 [0.323, 0.396] | 0.693 [0.662, 0.721] | 0.0047 [0.0016, 0.0084] | 16/16 |
| 3 | L3H13 | 0.876 [0.837, 0.922] | 0.818 [0.800, 0.834] | 0.0027 [0.0000, 0.0057] | 16/16 |

The next candidate's mean paper cost is 1.150. The all-head scatter is in
`teacher_forced_sweep16_20260727/analysis/attention_sweeping.png`; 48 top-K ground-truth heatmaps
are retained. This is quantitative evidence that stable AEAMs exist in Qwen3-TTS Base.

## Generated hardcase calibration

The generated calibration has 32 rows, all from `zh/hardcase.lst`: 19 enhanced/structural
hardcases (17 with explicit phrase/clause repetition) and 13 tongue-twister or loop sentences.
It is not the ordinary-control comparison. The current run-matched ASR groups are 9 success,
5 repeat-or-insertion, 9 omission, and 9 other failures. Repeat-or-insertion is provisional and
does not yet distinguish true repeated spans from ordinary insertions.

| Metric | Result |
|---|---:|
| Seed-TTS official utterance-macro error rate | 5.856% |
| Corpus aggregate error rate | 5.498% |
| Corpus substitution / deletion / insertion | 3.322% / 1.489% / 0.687% |
| Pinyin PER macro / corpus | 3.321% / 3.723% |
| Tone3-PER macro / corpus | 4.265% / 4.410% |

All 32 audio files and 14,336 head/sample records are retained. Top-K matrices were replayed
from the exact saved 16-codebook sequences, producing 96 diagnostic heatmaps. Replay versus
online-cached centers differ by only 0.025-0.035 text tokens on average, with a worst individual
row difference of 1.31 tokens; heatmaps are therefore close replays, not bit-identical cache
captures.

## Failure association

The 32-row calibration does **not** establish significant attention-error association. For
L3H0, repeat/insertion versus success has a monotonic-violation mean difference of +0.0357
(`95% CI [-0.0220, 0.1074]`, Cohen's d 0.615, AUROC 0.733
`[0.422, 0.956]`). Other backward-jump comparisons also cross zero/0.5. Omission forward-jump,
coverage, and endpoint comparisons are likewise non-significant and sometimes point in the
opposite direction. L3H1 and L3H13 do not improve this conclusion.

This negative result is retained. Representative heatmaps cannot replace the statistics.

## Decision

**Provisional gate B: stable AEAMs exist, but their relationship to generated repetition and
omission is not yet reliable.** Do not start alignment-only reward training from this result.
The next allowed work is top-K ensemble/ACI feasibility plus external ASR content signals.

Before a final Phase-0 gate, run the locked hard/control test, obtain manual true-repeat labels,
and repeat the bootstrap/AUROC analysis. The 200 length-matched controls are present in the
locked manifest but were not generated in this calibration run.
