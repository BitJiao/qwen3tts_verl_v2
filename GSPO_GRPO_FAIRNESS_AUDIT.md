# GRPO/GSPO fairness audit

## Group construction

Qwen3-TTS GRPO and GSPO use the same rollout grouping. Each prompt produces eight rollouts, and
both algorithms call the same `group_advantages` function on those eight rewards. GSPO does not
regroup by speaker, text type, or any other metadata. Therefore the current GSPO regression cannot
be attributed to reduced variance caused by a different grouping policy.

## Objective and optimization differences

GSPO replaces the GRPO sequence-NLL ratio with a length-normalized geometric mean of per-action
importance ratios. It preserves a fixed `1:0.3` total gradient contribution for codec-0 versus the
15 sub-talker branches. The completed runs also differ in optimization settings:

| Setting | GRPO-Tone3 | GSPO-Tone3 weighted 1:0.3 |
|---|---:|---:|
| Group size | 8 | 8 |
| Prompt batch | 4 | 4 |
| Rollouts per step | 32 | 32 |
| Steps | 1000 | 1000 |
| Learning rate | `1e-7` | `5e-8` |
| Policy epochs | 1 | 1 |
| Policy minibatches | 1 | 4 |
| Clip | `0.2` | low `0.0003`, high `0.0004` |
| KL coefficient | `0.01` | `0.0` |

The sampling parameters, data, rollout count, prompt batch, step count, and group construction are
matched, but optimizer step partitioning, LR, clipping, KL, and the policy objective are not. The
result is a useful algorithm-specific-default comparison, not the final controlled ablation.

## Completed result

| Model | zh/meta WER | zh/hard WER | zh/hard Tone3-PER |
|---|---:|---:|---:|
| Base | 0.955% | 6.532% | 4.264% |
| GRPO-Tone3 | 0.906% | 5.907% | 3.904% |
| GSPO-Tone3 | 0.969% | 6.275% | 4.079% |

GSPO improves the Base hard-set result but does not match GRPO. This does not show that GSPO is
intrinsically worse: one seed and the optimization differences above are confounded.

## Required controlled rerun

After the content/alignment reward is locked on dev, GRPO and GSPO must use identical data order,
seed, group size, prompt batch, rollout count, steps, sampling parameters, and total optimizer
updates. Algorithm-specific ratio definitions and clip ranges must be reported explicitly. The key
comparison requires at least three seeds, or two seeds plus paired per-sample bootstrap intervals if
budget forces the fallback specified in the experiment plan.
