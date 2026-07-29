"""Run the official Seed-TTS WavLM-large speaker-similarity metric."""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
from tqdm import tqdm

from recipe.qwen3_tts.seedtts_metrics import load_eval_items


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def score_similarity(
    meta: str,
    wav_dir: str,
    checkpoint: str,
    official_repo: str,
    output_dir: str,
    device: str,
    max_samples: int | None,
    s3prl_repo: str,
    wavlm_base_checkpoint: str,
) -> dict[str, object]:
    items = load_eval_items(meta, wav_dir, max_samples=max_samples)
    verification_dir = (
        Path(official_repo).expanduser().resolve()
        / "thirdparty"
        / "UniSpeech"
        / "downstreams"
        / "speaker_verification"
    )
    if not (verification_dir / "verification.py").is_file():
        raise FileNotFoundError(f"official Seed-TTS verification code not found: {verification_dir}")
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"WavLM checkpoint not found: {checkpoint_path}")
    s3prl_path = Path(s3prl_repo).expanduser().resolve()
    base_checkpoint_path = Path(wavlm_base_checkpoint).expanduser().resolve()
    if not (s3prl_path / "hubconf.py").is_file():
        raise FileNotFoundError(f"s3prl source not found: {s3prl_path}")
    if not base_checkpoint_path.is_file():
        raise FileNotFoundError(f"WavLM-Large base checkpoint not found: {base_checkpoint_path}")

    # PyTorch 2.6 changed torch.load's default. This is the official pickle
    # checkpoint (SHA256 documented by the setup script), so opt in explicitly.
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    sys.path.insert(0, str(s3prl_path))
    sys.path.insert(0, str(verification_dir))
    with _working_directory(verification_dir):
        import torch

        # The vendored official ECAPA module imports a fairseq-only helper even
        # though WavLM does not use it. Stub that unused symbol so SIM does not
        # require an obsolete fairseq build.
        unused_utils = types.ModuleType("models.utils")
        unused_utils.UpstreamExpert = object
        sys.modules.setdefault("models.utils", unused_utils)

        original_hub_load = torch.hub.load

        def local_hub_load(repo_or_dir: str, model: str, *args: object, **kwargs: object) -> object:
            if repo_or_dir == "s3prl/s3prl" and model == "wavlm_large":
                return original_hub_load(
                    str(s3prl_path),
                    "wavlm_local",
                    *args,
                    source="local",
                    ckpt=str(base_checkpoint_path),
                    **kwargs,
                )
            return original_hub_load(repo_or_dir, model, *args, **kwargs)

        torch.hub.load = local_hub_load
        from verification import verification

        model = None
        rows = []
        for item in tqdm(items, desc="seedtts-sim"):
            base = {
                "utt_id": item.utt_id,
                "generated_audio": item.generated_audio,
                "reference_audio": item.ref_audio,
            }
            if not Path(item.generated_audio).is_file() or not item.ref_audio or not Path(item.ref_audio).is_file():
                rows.append({**base, "status": "missing", "similarity": None})
                continue
            try:
                similarity, model = verification(
                    "wavlm_large",
                    item.generated_audio,
                    item.ref_audio,
                    use_gpu=device.startswith("cuda"),
                    checkpoint=str(checkpoint_path),
                    wav1_start_sr=0,
                    wav2_start_sr=0,
                    wav1_end_sr=-1,
                    wav2_end_sr=-1,
                    model=model,
                    device=device,
                )
                rows.append({**base, "status": "ok", "similarity": float(similarity.cpu().item())})
            except Exception as exc:
                rows.append({**base, "status": "error", "similarity": None, "error": repr(exc)})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "sim_details.jsonl"
    with details_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    scores = [float(row["similarity"]) for row in rows if row.get("status") == "ok"]
    summary: dict[str, object] = {
        "evaluated": len(scores),
        "failed": len(rows) - len(scores),
        "similarity_mean": float(np.mean(scores)) if scores else None,
        "similarity_variance": float(np.var(scores)) if scores else None,
        "checkpoint": str(checkpoint_path),
        "details": str(details_path),
    }
    (out_dir / "sim_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Official Seed-TTS WavLM-large SIM evaluation.")
    parser.add_argument("--meta", required=True)
    parser.add_argument("--wav_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--checkpoint", default=str(_repo_root() / "models" / "seedtts" / "wavlm_large_finetune.pth"))
    parser.add_argument("--official_repo", default=str(_repo_root() / "third_party" / "seed-tts-eval"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--s3prl_repo", default=str(_repo_root() / "third_party" / "s3prl"))
    parser.add_argument(
        "--wavlm_base_checkpoint",
        default=str(_repo_root() / "models" / "seedtts" / "WavLM-Large.pt"),
    )
    args = parser.parse_args()
    output_dir = args.output_dir or str(Path(args.wav_dir).resolve() / "metrics")
    summary = score_similarity(
        args.meta,
        args.wav_dir,
        args.checkpoint,
        args.official_repo,
        output_dir,
        args.device,
        args.max_samples,
        args.s3prl_repo,
        args.wavlm_base_checkpoint,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
