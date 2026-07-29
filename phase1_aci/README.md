# Phase 1: Attention-Constrained Inference

Qwen3-TTS Base has three selected AEAM heads in layer 3: `L3H0`, `L3H1`, and `L3H13`.
ACI applies a separate CMask to each selected head. It does not constrain the other 13 heads in
layer 3 and does not describe the whole layer as an alignment layer.

The implementation follows paper Eq. 2 online. For speech query row `t`, the mask center is
`argmin_l d[t-1,l]` for DP or the previous row's argmax for the naive baseline. Only the current
query row is changed. This is the paper's last-row strategy; Qwen3-TTS KV caching means a
history-kept experiment would require recomputing the entire generated prefix at every step.

Top-K uses the paper behavior: all selected AEAMs are constrained independently using their own
attention values and DP states. It is not an unfaithful majority vote over heads.

Fixed `rho=1/2/3` runs are stress sweeps requested for calibration. The faithful entropy-derived
paper radii are `L3H0=4`, `L3H1=4`, and `L3H13=8` and are evaluated as `dp_top3_paper_rho`.

Run the calibration generation and evaluation queue with:

```bash
ACI_GPU=2 bash scripts/run_aci_calibration_ablation.sh
```

Summarize all completed conditions with:

```bash
PYTHONPATH=$PWD .seedtts-eval-venv/bin/python -m phase1_aci.summarize
```

Every run retains resolved config, seeds, input hash, audio, codec arrays, normalized selected-head
matrices, online centers, DP/argmax positions, mask centers, official per-sample ASR/edit paths,
S/D/I, Pinyin PER, and Tone3-PER.
