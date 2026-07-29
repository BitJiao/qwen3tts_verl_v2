# Reward Ablation V2 Protocol

Status timestamp: 2026-07-29 16:49 Asia/Shanghai.

## Locked common setup

- Initialization: `checkpoints/qwen3_tts_grpo_hardcase_qwen3asr_pinyin_tone3_from_base_4gpu_full/global_step_1000`.
- Data: `data/alignment_train_hard4000_curated2000_seed20260729.jsonl`, 6000 samples.
- Data SHA-256: `914a76451dcc35bc118abb0d66fa2a476a538ff555863c6b33e45aeb187b37b7`.
- Algorithm: GRPO; group size 8; prompt batch 4; 1500 steps; seed 1.
- Sampling: temperature 0.9, top-k 50, top-p 1.0, maximum 1024 acoustic tokens.
- Optimization: learning rate `1e-7`, one policy epoch/minibatch, clip 0.2, KL coefficient 0.01.
- Evaluation: Seed-TTS `zh/meta` and `zh/hard`, official utterance-mean error and Corpus aggregation, S/D/I, Pinyin PER, Tone3-PER.

Every full training condition is an independent branch from the locked
initialization. Conditions are not sequential continuation training.

## Conditions

| Order | Condition | Reward |
| --- | --- | --- |
| 1 | Current structured | `1 - (S+1.5D+1.5I)/N + posterior tie-break - duration guard` |
| 2 | Weighted S/D/I | `max(0, 1 - (S+1.5D+1.5I)/N)` |
| 3 | Min Tone3 P/R | `min(Tone3 precision, Tone3 recall)` |
| 4 | Min Tone3 P/R + AEAM | condition 3 minus `0.25 * AEAM soft penalty` |
| 5 | Fixed ACI | paired no-mask versus top-3 median DP, `rho=3`, on condition 4 |

Condition 2 disables ASR posterior scoring, duration, and the reset detector.
Condition 4 reads actual post-softmax attention from `L3H0`, `L3H1`, and
`L3H13`. It does not infer backward motion from a monotonic edit path.

The AEAM penalty uses four bounded hinge terms per head: maximum backward jump,
maximum forward jump, soft coverage deficit, and absolute endpoint gap. The
threshold config SHA-256 is
`2fbc0ec8a2d09faba909480a93cabb00803248f05e5bd313add60813730e097a`.
Thresholds use only nine successful calibration samples: 95th percentiles for
jumps and endpoint gap, and the 5th percentile for coverage.

## Queue

- Active training tmux: `alignment_reward_pbc2000_queue`.
- Follow-up tmux: `reward_ablation_v2_seed1`.
- Follow-up log: `logs/reward_ablation_v2_seed1_queue.log`.
- Follow-up command: `bash scripts/run_reward_ablation_v2_queue.sh`.
- Unit verification: 35 focused tests passed on 2026-07-29.
- Current structured progress at the timestamp above: 238/1500, ETA approximately 2026-07-30 05:29.

The legacy reset-aware and GSPO continuation was superseded before launch. The
current structured run and its evaluation remain intact.
