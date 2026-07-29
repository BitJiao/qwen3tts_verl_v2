# Qwen3-TTS Base Attention Architecture Audit

Status: architecture and capture-path audit complete; full-layer calibration identifies three
AEAM heads, while the locked hard/control failure-association test remains pending. This document
did not assume that AEAMs were confined to early layers.

## Audited artifacts

- Model: `/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base`
- Qwen3-TTS source: `/opt/data/private/jsj/Qwen3-TTS-main`
- PyTorch `2.3.1+cu121`; Transformers `4.57.3`
- Model config SHA-256: `b4f01752d15a488abde3e1ab44723ae4f4b9e68a4037257b098b3737893cc1f9`
- `modeling_qwen3_tts.py` SHA-256: `acbdfa8f586ed33bfc4b868b238ec61f800ae74d24e065abdb69e751e3fd45e4`
- `qwen3_tts_model.py` SHA-256: `e1da450732857c1f5fe3e36ebab85db2f6dc6a48caaff6973f463384e30275e4`
- `finetuning/dataset.py` SHA-256: `fd15ee9e71822d9fc1cdf8eb6d6f042836d186e95de5920087d80828cf98a1cb`

The source checkout has no Git metadata, so file hashes, rather than a commit ID, are the
reproducible source identity.

## Generation path

The public inference wrapper constructs assistant/reference chat templates, tokenizes them,
encodes the reference waveform into 16 codec groups, and invokes
`Qwen3TTSForConditionalGeneration.generate`. The main Talker generates codec group 0
autoregressively. For every accepted group-0 token, the five-layer code predictor generates
codec groups 1-15. Finally, the speech tokenizer decodes the reference and generated codec
sequence and the wrapper removes the reference prefix from the waveform.

The Phase-0 scan targets the **main Talker**, because its autoregressive query rows have the
complete text/reference/generated-audio KV history. Code-predictor attention is a separate
within-frame process and is not used as the candidate AEAM surface.

Relevant source locations:

- Prompt construction/tokenization: `qwen_tts/inference/qwen3_tts_model.py`, lines 269-281 and 470-633.
- ICL embedding construction: `modeling_qwen3_tts.py`, lines 1973-2024.
- Autoregressive generation: `modeling_qwen3_tts.py`, lines 2027-2297.
- Talker forward/cache path: `modeling_qwen3_tts.py`, lines 1431-1565 and 1640-1748.
- Manual eager attention and Talker attention: `modeling_qwen3_tts.py`, lines 634-659 and 727-805.

## Exact non-streaming ICL sequence boundaries

All intervals below are zero-based and half-open in the main Talker KV sequence. Let `R` be
the number of reference-text BPE tokens (`ref_ids[:, 3:-2]`), `L` the number of target-text
BPE tokens (`input_ids[:, 3:-5]`), and `A` the number of reference codec frames.

For the evaluated Seed-TTS voice-clone path (`language=Chinese`, speaker embedding present,
`non_streaming_mode=True`):

| Segment | Span | Length |
|---|---:|---:|
| Role/language/speaker/control prefix | `[0, 9)` | 9 |
| Reference text | `[9, 9+R)` | `R` |
| Target text | `[9+R, 9+R+L)` | `L` |
| Text EOS | `[9+R+L, 10+R+L)` | 1 |
| Reference codec BOS | `[10+R+L, 11+R+L)` | 1 |
| Reference audio codec frames | `[11+R+L, 11+R+L+A)` | `A` |
| First generated target-audio query | index `11+R+L+A` | - |

With `language=Auto`, the prefix is 8 rather than 9. The implementation computes every span
from the actual token tensors and writes it into each sample result; it does not infer spans
from decoded strings.

The default streaming-simulation path (`non_streaming_mode=False`) is materially different:
text and reference-codec embeddings overlap, and remaining target-text embeddings are added
to successive target-audio query positions. A single target-text **key** span is therefore
not defined there. Phase 0 deliberately locks `non_streaming_mode=True`; conclusions must not
be transferred to streaming mode without a separate boundary definition and experiment.

The supervised `TTSDataset` uses a different speaker/x-vector layout from ICL inference.
Training-time attention masks or rewards must derive boundaries from the training batch rather
than reuse the inference constant prefix.

## Attention implementation

| Component | Layers | Hidden | Query heads | KV heads | Head dim | Attention |
|---|---:|---:|---:|---:|---:|---|
| Main Talker | 28 | 2048 | 16 | 8 | 128 | causal GQA, full context |
| Code predictor | 5 | 1024 | 16 | 8 | 128 | causal GQA, full context |

Both use two query heads per KV head. Sliding-window attention is disabled. The eager path
computes scaled dot-product scores, applies the causal mask, performs softmax in FP32, casts
the probabilities to the query dtype, and returns post-softmax weights. Flash/SDPA dispatches
through Transformers' attention interfaces and cannot be assumed to return weights.

Phase 0 therefore loads with `attn_implementation=eager`. Read-only forward hooks consume the
returned attention tensor after the module has computed its output. A deterministic smoke test
generated identical codec tensors with and without hooks (7 tokens; identical SHA-256
`d6022a...d93e`). The tested sample then captured 15 decode rows for all 448 main-Talker query
heads. This establishes capture parity for the smoke case, not global numeric equivalence
between eager and Flash/SDPA kernels.

## What is retained

For each target-audio query and each head, the hook slices only `key=target_text`, then
immediately reduces the row to:

- target-text attention mass before crop normalization;
- row entropy and expected attention center;
- argmax-visited columns and per-column maximum probability.

Prefill maps and full four-dimensional tensors are discarded. Candidate heads can optionally
retain their center trajectories after dev selection. A low-entropy crop is invalid evidence
when its pre-normalization target-text mass is negligible, so dev head selection includes a
target-text-mass floor and reports the mass explicitly.

## Two distinct Phase-0 attention paths

The paper's Attention Sweeping is not performed on erroneous generated audio. It explicitly
uses ground-truth text-speech pairs in a teacher-forced forward pass. This implementation keeps
that requirement separate from failure diagnosis:

1. `capture_teacher_forced.py` uses 16 deterministic Seed-TTS ground-truth pairs. It obtains the
   exact non-streaming ICL prefill through the official generation builder, encodes the real
   target waveform into all 16 codec groups, appends their summed embeddings, and performs one
   causal full forward. Target-audio queries begin at the same `target_audio_start` boundary.
   These maps plus forced alignments determine whether a head satisfies the paper criterion.
2. `capture_attention.py` performs normal autoregressive generation on the locked diagnostic
   set. These maps are joined only to ASR/manual labels from the same generated audio and test
   whether repetition/omission co-occurs with backward/forward attention behavior.

A generated utterance force-aligned against its requested text is not substituted for the
paper's ground-truth pair, particularly because an omission or truncation can make that forced
alignment degenerate.

## ACI paper reproduction

`phase0_attention/aci_metrics.py` implements the paper equations literally:

1. row-normalized entropy averaged over audio queries;
2. attention centers and DP with start at the first text token, end at the last token, and only
   stay/advance-one transitions;
3. the published alignment cost, including its additional outer `1/T`, while also reporting a
   clearly named non-double-normalized diagnostic;
4. AEAM criterion `C_E + C_A < 2*tau` with paper default `tau=1`;
5. ACI radius `rho = round(8*C_E)+1` and unmasked interval
   `[center-rho+1, center+rho-1]`.

The paper alignment term requires an external forced-alignment reference. Without one, the
code reports only `preliminary_nonpaper_score`; this score cannot establish AEAM existence.
No local `Qwen3-ForcedAligner-0.6B` checkpoint was present at initial audit time. It was then
downloaded to `/opt/data/private/jsj/Qwen3-ForcedAligner-0.6B`; model-weights SHA-256 is
`47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7`. Alignment outputs must
pass duration-coverage and unique-token-time quality gates before entering the criterion.

## Phase-0 decision status

Attention Sweeping over all 28 layers and 448 query heads identifies **L3H0, L3H1, and L3H13**
as the only top-K heads below the locked paper threshold. The conclusion is head-specific: three
heads in layer 3 emerged as alignment trackers; it is incorrect to assign alignment to the whole
layer or to the first three layers. The other 13 heads in layer 3 were not selected.

The provisional gate is **B**. AEAM existence is established on teacher-forced ground-truth
pairs, but the 32-row generated calibration does not establish significant association between
AEAM trajectory failures and repeated/omitted speech. The final A/B/C decision awaits the locked
568-row hard/control run with same-run ASR and manual labels.
