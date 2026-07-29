#!/usr/bin/env python3
"""Plot preselected attention maps with trajectories and run labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def run(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    sample_rows = _read_jsonl(Path(args.samples or run_dir / "samples.jsonl"))
    samples = {row["id"]: row for row in sample_rows}
    labels = samples
    if args.evaluated_samples:
        labels = {row["id"]: row for row in _read_jsonl(Path(args.evaluated_samples))}
    try:
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(args.tts_model, fix_mistral_regex=True)
    except ImportError:
        processor = None
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for map_path in sorted((run_dir / "attention_maps").glob("*.npz")):
        sample_id = map_path.stem
        sample = samples[sample_id]
        with np.load(map_path) as maps:
            for name in maps.files:
                matrix = maps[name]
                token_ids = sample.get("target_token_ids")
                if token_ids is None:
                    tokens = [str(index) for index in range(matrix.shape[1])]
                elif processor is not None:
                    tokens = processor.convert_ids_to_tokens(token_ids)
                else:
                    tokens = [str(value) for value in token_ids]
                centers = matrix @ np.arange(matrix.shape[1], dtype=np.float64)
                figure, axis = plt.subplots(figsize=(max(7.0, matrix.shape[1] * 0.16), 5.2))
                image = axis.imshow(matrix, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
                axis.plot(centers, np.arange(matrix.shape[0]), color="cyan", linewidth=0.8, label="expected center")
                axis.set_xlabel("target text BPE token")
                axis.set_ylabel("target audio codec query")
                axis.set_xticks(np.arange(len(tokens)))
                axis.set_xticklabels(tokens, rotation=90, fontsize=6)
                label = labels.get(sample_id, {}).get("run_failure_label", "unlabeled")
                axis.set_title(f"{sample_id} | {name} | {label}")
                axis.legend(loc="upper left", fontsize=7)
                figure.colorbar(image, ax=axis, label="attention within target-text crop")
                figure.tight_layout()
                figure.savefig(output / f"{sample_id}__{name}.png", dpi=180)
                plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--samples")
    parser.add_argument("--evaluated_samples")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--tts_model", default="/opt/data/private/jsj/Qwen3-TTS-12Hz-1.7B-Base")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
