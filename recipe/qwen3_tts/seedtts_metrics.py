"""Seed-TTS intelligibility evaluation with ASR-floor diagnostics.

The official Seed-TTS protocol uses Paraformer-zh for Mandarin and
Whisper-large-v3 for English. Mandarin "WER" is calculated over characters,
so this module also reports it as CER and adds pinyin-level diagnostics.
"""

from __future__ import annotations

import argparse
import json
import re
import string
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from tqdm import tqdm


@dataclass(frozen=True)
class EvalItem:
    utt_id: str
    ref_text: str
    ref_audio: str | None
    target_text: str
    generated_audio: str
    ground_truth_audio: str | None


@dataclass(frozen=True)
class ErrorCounts:
    substitutions: int
    deletions: int
    insertions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        if self.reference_length == 0:
            return float(self.errors > 0)
        return self.errors / self.reference_length


_ASCII_PUNCTUATION = set(string.punctuation) - {"'"}


def _resolve_audio(path: str | None, base_dir: Path) -> str | None:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return str(candidate.resolve())


def load_eval_items(meta_path: str, wav_dir: str, max_samples: int | None = None) -> list[EvalItem]:
    meta = Path(meta_path).expanduser().resolve()
    generated_dir = Path(wav_dir).expanduser().resolve()
    if (generated_dir / "wav_res").is_dir():
        generated_dir = generated_dir / "wav_res"

    items: list[EvalItem] = []
    with meta.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            fields = [field.strip() for field in line.split("|")]
            if len(fields) not in {4, 5}:
                raise ValueError(f"{meta}:{line_number}: expected 4 or 5 fields, got {len(fields)}")
            utt_id, ref_text, ref_audio, target_text = fields[:4]
            generated_audio = generated_dir / f"{utt_id.removesuffix('.wav')}.wav"

            explicit_gt = fields[4] if len(fields) == 5 else None
            ground_truth = _resolve_audio(explicit_gt, meta.parent)
            if ground_truth is None:
                inferred_gt = meta.parent / "wavs" / f"{utt_id.removesuffix('.wav')}.wav"
                ground_truth = str(inferred_gt.resolve()) if inferred_gt.is_file() else None

            items.append(
                EvalItem(
                    utt_id=utt_id,
                    ref_text=ref_text,
                    ref_audio=_resolve_audio(ref_audio, meta.parent),
                    target_text=target_text,
                    generated_audio=str(generated_audio),
                    ground_truth_audio=ground_truth,
                )
            )
            if max_samples is not None and len(items) >= max_samples:
                break
    return items


def normalize_text(text: str, language: str) -> str:
    text = str(text or "").strip()
    if language == "zh":
        try:
            import zhconv

            text = zhconv.convert(text, "zh-cn")
        except ImportError:
            pass
    else:
        text = text.lower()

    normalized = []
    for char in text:
        if char in _ASCII_PUNCTUATION or (char != "'" and unicodedata.category(char).startswith("P")):
            continue
        normalized.append(char)
    return re.sub(r"\s+", " ", "".join(normalized)).strip()


def tokenize(text: str, language: str) -> list[str]:
    text = normalize_text(text, language)
    if language == "zh":
        return [char for char in text if not char.isspace()]
    return text.split()


def align_tokens(
    reference: list[str], hypothesis: list[str]
) -> tuple[ErrorCounts, list[tuple[str, str | None, str | None]]]:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    costs = np.zeros((rows, cols), dtype=np.int32)
    backtrace = np.empty((rows, cols), dtype=np.int8)
    costs[:, 0] = np.arange(rows)
    costs[0, :] = np.arange(cols)
    backtrace[1:, 0] = 1  # deletion
    backtrace[0, 1:] = 2  # insertion

    for i in range(1, rows):
        for j in range(1, cols):
            substitution_cost = costs[i - 1, j - 1] + (reference[i - 1] != hypothesis[j - 1])
            deletion_cost = costs[i - 1, j] + 1
            insertion_cost = costs[i, j - 1] + 1
            best = min(substitution_cost, deletion_cost, insertion_cost)
            costs[i, j] = best
            # Prefer a diagonal alignment when costs tie; it makes substitution
            # and homophone diagnostics stable across runs.
            backtrace[i, j] = 0 if substitution_cost == best else (1 if deletion_cost == best else 2)

    operations: list[tuple[str, str | None, str | None]] = []
    substitutions = deletions = insertions = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        action = int(backtrace[i, j])
        if i and j and action == 0:
            ref_token, hyp_token = reference[i - 1], hypothesis[j - 1]
            if ref_token == hyp_token:
                operations.append(("equal", ref_token, hyp_token))
            else:
                substitutions += 1
                operations.append(("substitute", ref_token, hyp_token))
            i -= 1
            j -= 1
        elif i and (j == 0 or action == 1):
            deletions += 1
            operations.append(("delete", reference[i - 1], None))
            i -= 1
        else:
            insertions += 1
            operations.append(("insert", None, hypothesis[j - 1]))
            j -= 1
    operations.reverse()
    return ErrorCounts(substitutions, deletions, insertions, len(reference)), operations


def _pinyin_candidates(tokens: Iterable[str]) -> list[frozenset[str]] | None:
    """Return tone-free pronunciation sets, retaining polyphonic alternatives."""
    try:
        from pypinyin import Style, pinyin
    except ImportError:
        return None
    values = pinyin(
        "".join(tokens),
        style=Style.NORMAL,
        heteronym=True,
        neutral_tone_with_five=False,
        errors=lambda value: [[char] for char in value],
    )
    return [frozenset(value) for value in values]


def calculate_error(reference: str, hypothesis: str, language: str) -> dict[str, Any]:
    reference_tokens = tokenize(reference, language)
    hypothesis_tokens = tokenize(hypothesis, language)
    counts, operations = align_tokens(reference_tokens, hypothesis_tokens)
    result: dict[str, Any] = {
        **asdict(counts),
        "errors": counts.errors,
        "error_rate": counts.error_rate,
    }
    if language != "zh":
        return result

    ref_pinyin = _pinyin_candidates(reference_tokens)
    hyp_pinyin = _pinyin_candidates(hypothesis_tokens)
    if ref_pinyin is None or hyp_pinyin is None:
        result.update({"pinyin_error_rate": None, "homophone_substitutions": None})
        return result

    # Candidate sets make the diagnostic tolerant of polyphonic characters.
    # For example, 地/的 share "de" even though a dictionary's first reading
    # for 地 is often "di".
    rows = len(ref_pinyin) + 1
    cols = len(hyp_pinyin) + 1
    pinyin_costs = np.zeros((rows, cols), dtype=np.int32)
    pinyin_costs[:, 0] = np.arange(rows)
    pinyin_costs[0, :] = np.arange(cols)
    for i in range(1, rows):
        for j in range(1, cols):
            substitution_cost = pinyin_costs[i - 1, j - 1] + int(
                ref_pinyin[i - 1].isdisjoint(hyp_pinyin[j - 1])
            )
            pinyin_costs[i, j] = min(
                substitution_cost,
                pinyin_costs[i - 1, j] + 1,
                pinyin_costs[i, j - 1] + 1,
            )
    pinyin_error_rate = (
        float(pinyin_costs[-1, -1]) / len(ref_pinyin)
        if ref_pinyin
        else float(bool(hyp_pinyin))
    )
    homophone_substitutions = 0
    substitution_pairs: list[dict[str, str]] = []
    ref_index = hyp_index = 0
    for operation, ref_token, hyp_token in operations:
        if operation == "substitute" and ref_token is not None and hyp_token is not None:
            shared = ref_pinyin[ref_index] & hyp_pinyin[hyp_index]
            homophone_substitutions += int(bool(shared))
            substitution_pairs.append(
                {
                    "reference": ref_token,
                    "hypothesis": hyp_token,
                    "pinyin": "/".join(sorted(shared)),
                }
            )
        if operation != "insert":
            ref_index += 1
        if operation != "delete":
            hyp_index += 1
    result.update(
        {
            "pinyin_error_rate": pinyin_error_rate,
            "homophone_substitutions": homophone_substitutions,
            "substitution_pairs": substitution_pairs,
        }
    )
    return result


class ParaformerTranscriber:
    def __init__(self, model: str, device: str):
        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise RuntimeError("Paraformer evaluation requires funasr; run scripts/setup_seedtts_eval.sh") from exc
        self.model = AutoModel(model=model, device=device, disable_update=True)

    def __call__(self, audio_path: str) -> str:
        result = self.model.generate(input=audio_path, batch_size_s=300)
        return str(result[0].get("text", ""))


class WhisperTranscriber:
    def __init__(self, model: str, device: str, language: str):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.torch = torch
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.language = "zh" if language == "zh" else "en"
        self.processor = AutoProcessor.from_pretrained(model)
        # Match the official Seed-TTS evaluator, which runs Whisper in FP32.
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model).to(self.device).eval()

    def __call__(self, audio_path: str) -> str:
        import soundfile as sf
        from scipy.signal import resample_poly

        wav, sample_rate = sf.read(audio_path, always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sample_rate != 16000:
            wav = resample_poly(wav, 16000, sample_rate)
        inputs = self.processor(
            wav,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        features = inputs.input_features.to(self.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)
        with self.torch.inference_mode():
            predicted = self.model.generate(
                features,
                attention_mask=attention_mask,
                language=self.language,
                task="transcribe",
            )
        return str(self.processor.batch_decode(predicted, skip_special_tokens=True)[0])


def _load_transcripts(path: str) -> dict[tuple[str, str], str]:
    transcripts: dict[tuple[str, str], str] = {}
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            source = str(row.get("source", "generated"))
            transcripts[(str(row["utt_id"]), source)] = str(row.get("hypothesis", row.get("text", "")))
    return transcripts


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row.get("status") == "ok"]
    if not valid:
        return {"evaluated": 0, "failed": len(rows)}
    total_ref = sum(int(row["reference_length"]) for row in valid)
    total_errors = sum(int(row["errors"]) for row in valid)
    substitutions = sum(int(row["substitutions"]) for row in valid)
    homophones = sum(int(row.get("homophone_substitutions") or 0) for row in valid)
    pinyin_rates = [float(row["pinyin_error_rate"]) for row in valid if row.get("pinyin_error_rate") is not None]
    return {
        "evaluated": len(valid),
        "failed": len(rows) - len(valid),
        "mean_utterance_error_rate": float(np.mean([row["error_rate"] for row in valid])),
        "corpus_error_rate": total_errors / total_ref if total_ref else None,
        "mean_pinyin_error_rate": float(np.mean(pinyin_rates)) if pinyin_rates else None,
        "substitution_rate": substitutions / total_ref if total_ref else None,
        "deletion_rate": sum(int(row["deletions"]) for row in valid) / total_ref if total_ref else None,
        "insertion_rate": sum(int(row["insertions"]) for row in valid) / total_ref if total_ref else None,
        "homophone_substitutions": homophones if pinyin_rates else None,
        "homophone_share_of_substitutions": homophones / substitutions if substitutions and pinyin_rates else None,
    }


def evaluate(
    items: list[EvalItem],
    transcribe: Callable[[str], str] | None,
    language: str,
    output_dir: str,
    score_ground_truth: bool,
    transcript_path: str | None,
) -> dict[str, Any]:
    cached = _load_transcripts(transcript_path) if transcript_path else {}
    rows: list[dict[str, Any]] = []
    sources = ("generated", "ground_truth") if score_ground_truth else ("generated",)
    for item in tqdm(items, desc="seedtts-asr"):
        for source in sources:
            audio_path = item.generated_audio if source == "generated" else item.ground_truth_audio
            base = {"utt_id": item.utt_id, "source": source, "audio_path": audio_path, "reference": item.target_text}
            if not audio_path or not Path(audio_path).is_file():
                rows.append({**base, "status": "missing", "error": "audio file not found"})
                continue
            try:
                hypothesis = cached.get((item.utt_id, source))
                if hypothesis is None:
                    if transcribe is None:
                        raise RuntimeError(f"missing cached transcript for {item.utt_id}/{source}")
                    hypothesis = transcribe(audio_path)
                metrics = calculate_error(item.target_text, hypothesis, language)
                rows.append({**base, "status": "ok", "hypothesis": hypothesis, **metrics})
            except Exception as exc:
                rows.append({**base, "status": "error", "error": repr(exc)})

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    details_path = out_dir / "asr_details.jsonl"
    with details_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    generated = [row for row in rows if row["source"] == "generated"]
    ground_truth = [row for row in rows if row["source"] == "ground_truth"]
    summary: dict[str, Any] = {
        "language": language,
        "metric_name": "CER" if language == "zh" else "WER",
        "generated": _summarize(generated),
        "ground_truth_asr_floor": _summarize(ground_truth) if score_ground_truth else None,
        "details": str(details_path),
    }
    generated_by_id = {row["utt_id"]: row for row in generated if row.get("status") == "ok"}
    ground_truth_by_id = {row["utt_id"]: row for row in ground_truth if row.get("status") == "ok"}
    paired_ids = sorted(generated_by_id.keys() & ground_truth_by_id.keys())
    summary["paired_asr_floor_samples"] = len(paired_ids)
    summary["generated_minus_asr_floor"] = (
        float(
            np.mean(
                [
                    generated_by_id[utt_id]["error_rate"] - ground_truth_by_id[utt_id]["error_rate"]
                    for utt_id in paired_ids
                ]
            )
        )
        if paired_ids
        else None
    )
    (out_dir / "asr_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Official-style Seed-TTS WER/CER with ASR-floor diagnostics.")
    parser.add_argument("--meta", required=True, help="Seed-TTS meta.lst or hardcase.lst")
    parser.add_argument("--wav_dir", required=True, help="Generated wav directory or generation output root")
    parser.add_argument("--output_dir", default=None, help="Defaults to WAV_DIR/metrics")
    parser.add_argument("--language", choices=["zh", "en"], default="zh")
    parser.add_argument(
        "--asr_backend",
        choices=["official", "paraformer", "whisper", "transcript"],
        default="official",
    )
    parser.add_argument("--asr_model", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--transcript_jsonl", default=None, help="Reuse transcripts instead of loading ASR")
    parser.add_argument("--score_ground_truth", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    items = load_eval_items(args.meta, args.wav_dir, max_samples=args.max_samples)
    if not items:
        raise SystemExit("no evaluation samples found")

    backend = args.asr_backend
    if backend == "official":
        backend = "paraformer" if args.language == "zh" else "whisper"
    transcribe: Callable[[str], str] | None
    if backend == "transcript" or args.transcript_jsonl:
        if not args.transcript_jsonl:
            raise SystemExit("--transcript_jsonl is required for --asr_backend transcript")
        transcribe = None
    elif backend == "paraformer":
        transcribe = ParaformerTranscriber(args.asr_model or "paraformer-zh", args.device)
    else:
        transcribe = WhisperTranscriber(
            args.asr_model or "openai/whisper-large-v3",
            args.device,
            args.language,
        )

    output_dir = args.output_dir or str(Path(args.wav_dir).resolve() / "metrics")
    summary = evaluate(
        items,
        transcribe,
        args.language,
        output_dir,
        args.score_ground_truth,
        args.transcript_jsonl,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
