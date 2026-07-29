# Phase 0 attention diagnostics

This directory provides the non-streaming Qwen3-TTS Base audit and streaming all-head scan.
Generated runs are isolated under `phase0_attention/runs/` and are intentionally gitignored.

## Rebuild the locked diagnostic manifest

The checked-in manifest contains 400 existing repeated-text hard cases plus 200 deterministic,
length-matched controls. Calibration contains 32 stratified hard cases; all remaining rows are
test and must not be used for threshold/head selection.

```bash
/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.build_diagnostic_manifest \
  --output phase0_attention/data/diagnostic_manifest.jsonl
```

## All-layer/all-head calibration capture

```bash
PYTHONPATH=$PWD:/opt/data/private/jsj/Qwen3-TTS-main \
/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.capture_attention \
  --input phase0_attention/data/diagnostic_manifest.jsonl \
  --split calibration \
  --output_dir phase0_attention/runs/base_eager_calibration_seed20260727 \
  --model_path /opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base \
  --device cuda:0 --seed 20260727 --min_free_gib 12 --save_centers
```

The command writes audio, codec arrays, exact token boundaries, per-head sufficient statistics,
the resolved config, source-input hash, hook-parity result, and a `meta.lst` containing exactly
the generated samples.

## Faithful ground-truth Attention Sweeping

This is separate from the generated failure-diagnostic scan above.

```bash
PYTHONPATH=$PWD .seedtts-eval-venv/bin/python \
  -m phase0_attention.build_sweep_manifest --count 16 \
  --output phase0_attention/data/aeam_sweep_manifest.jsonl

PYTHONPATH=$PWD:/opt/data/private/jsj/Qwen3-TTS-main \
/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.capture_teacher_forced \
  --input phase0_attention/data/aeam_sweep_manifest.jsonl \
  --output_dir phase0_attention/runs/teacher_forced_sweep16_20260727 \
  --device cuda:1
```

Run `forced_align_run`, `attach_alignment_metrics`, and `analyze_heads` on this directory with
`--split aeam_sweep_calibration`. The generated diagnostic scan is used only for failure-group
association after the candidate heads are selected here.

## Label exactly this run

```bash
NUM_JOBS=1 GPU_DEVICES=0 \
  bash phase0_attention/run_official_wer.sh \
  phase0_attention/runs/base_eager_calibration_seed20260727/meta.lst \
  phase0_attention/runs/base_eager_calibration_seed20260727/audio zh \
  phase0_attention/runs/base_eager_calibration_seed20260727/official_wer.txt

PYTHONPATH=$PWD /opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.label_run \
  --samples phase0_attention/runs/base_eager_calibration_seed20260727/samples.jsonl \
  --official_wer phase0_attention/runs/base_eager_calibration_seed20260727/official_wer.txt \
  --output phase0_attention/runs/base_eager_calibration_seed20260727/evaluated_samples.jsonl
```

`label_run` preserves the official utterance-macro error rate and separately reports corpus
error, substitution/deletion/insertion, Pinyin PER, and Tone3-PER in both macro and corpus forms.

## Forced alignment and formal paper criterion

Use the **ground-truth teacher-forced** samples here. Do not force-align erroneous generated
audio against requested text and call it the paper criterion.

```bash
PYTHONPATH=$PWD:/opt/data/private/jsj/envs/qwen3asr_overlay \
/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.forced_align_run \
  --samples phase0_attention/runs/teacher_forced_sweep16_20260727/samples.jsonl \
  --output phase0_attention/runs/teacher_forced_sweep16_20260727/forced_alignments.jsonl \
  --aligner_model /opt/data/private/jsj/Qwen3-ForcedAligner-0.6B --device cuda:1

PYTHONPATH=$PWD .seedtts-eval-venv/bin/python \
  -m phase0_attention.attach_alignment_metrics \
  --head_metrics phase0_attention/runs/teacher_forced_sweep16_20260727/head_metrics.jsonl \
  --alignments phase0_attention/runs/teacher_forced_sweep16_20260727/forced_alignments.jsonl \
  --output phase0_attention/runs/teacher_forced_sweep16_20260727/head_metrics_aligned.jsonl

PYTHONPATH=$PWD .seedtts-eval-venv/bin/python \
  -m phase0_attention.analyze_heads \
  --manifest phase0_attention/data/aeam_sweep_manifest.jsonl \
  --head_metrics phase0_attention/runs/teacher_forced_sweep16_20260727/head_metrics_aligned.jsonl \
  --output_dir phase0_attention/runs/teacher_forced_sweep16_20260727/analysis \
  --split aeam_sweep_calibration --min_text_mass 0.1
```

After top-K is locked, rerun the same seeds with `--selected_heads L:H,...` in a new directory.
This writes row-normalized two-dimensional matrices under `attention_maps/`. Plot them with:

```bash
PYTHONPATH=$PWD:/opt/data/private/jsj/Qwen3-TTS-main \
/opt/data/private/jsj/Qwen3-TTS-main/.venv/bin/python \
  -m phase0_attention.plot_attention_maps \
  --run_dir phase0_attention/runs/SELECTED_HEAD_RUN \
  --evaluated_samples phase0_attention/runs/SELECTED_HEAD_RUN/evaluated_samples.jsonl \
  --output_dir phase0_attention/runs/SELECTED_HEAD_RUN/figures
```

## Tests

```bash
PYTHONPATH=$PWD .seedtts-eval-venv/bin/pytest -q tests/test_phase0_attention.py
```

Do not rank heads from the test split, reuse labels from another generation run, or call the
preliminary non-paper score an AEAM criterion. Forced-alignment references are required before
the paper criterion can be evaluated.
