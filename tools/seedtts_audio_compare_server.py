#!/usr/bin/env python3
"""Serve a browser UI for side-by-side Seed-TTS audio comparison."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import string
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urlparse


REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = Path(__file__).with_name("seedtts_audio_compare.html")


@dataclass(frozen=True)
class DatasetConfig:
    label: str
    meta: Path
    audio_dirs: dict[str, Path]


DATASETS = {
    "zh": DatasetConfig(
        label="中文",
        meta=REPO_ROOT / "results/seedtts_base_zh_meta/meta.lst",
        audio_dirs={
            "base": REPO_ROOT / "results/seedtts_base_zh_meta/wav_res",
            "char": REPO_ROOT / "results/seedtts_zh_qwen3asr_grpo_4gpu/wav_res",
            "pinyin": REPO_ROOT / "results/seedtts_subtalker_aligned_from_base_zh_meta/wav_res",
            "tone3": REPO_ROOT / "results/seedtts_pinyin_tone3_from_base_zh_meta/wav_res",
        },
    ),
    "en": DatasetConfig(
        label="英文",
        meta=REPO_ROOT / "results/seedtts_base_en_meta/meta.lst",
        audio_dirs={
            "base": REPO_ROOT / "results/seedtts_base_en_meta/wav_res",
            "char": REPO_ROOT / "results/seedtts_official_en_meta/wav_res",
            "pinyin": REPO_ROOT / "results/seedtts_subtalker_aligned_from_base_en_meta/wav_res",
            "tone3": REPO_ROOT / "results/seedtts_pinyin_tone3_from_base_en_meta/wav_res",
        },
    ),
    "hard": DatasetConfig(
        label="Hardcase",
        meta=REPO_ROOT / "results/seedtts_base_zh_hardcase/meta.lst",
        audio_dirs={
            "base": REPO_ROOT / "results/seedtts_base_zh_hardcase/wav_res",
            "char": REPO_ROOT / "results/seedtts_zh_hardcase_qwen3asr_grpo_4gpu/wav_res",
            "pinyin": REPO_ROOT / "results/seedtts_subtalker_aligned_from_base_zh_hardcase/wav_res",
            "tone3": REPO_ROOT / "results/seedtts_pinyin_tone3_from_base_zh_hardcase/wav_res",
        },
    ),
}

MODEL_KEYS = ("base", "char", "pinyin", "tone3")
COMPARISON_MODELS = MODEL_KEYS[1:]
FILTER_MODES = {
    "all",
    "base_ok_all_wrong",
    *(f"{model}_{direction}" for model in COMPARISON_MODELS for direction in ("improved", "regressed")),
}

FOCUSED_ITEM_ID = "raokouling-0115"
FOCUSED_OUTPUT_DIR = REPO_ROOT / "results/tts_model_comparison_raokouling_0115"
FOCUSED_AUDIO_DIR = FOCUSED_OUTPUT_DIR / "wav_res"
FOCUSED_MODELS = {
    "base": "Base",
    "char": "字符 GRPO",
    "pinyin": "拼音 GRPO（无声调）",
    "tone3": "声调 GRPO（TONE3）",
    "cosyvoice2": "CosyVoice2",
    "cosyvoice3": "CosyVoice3",
    "f5tts": "F5-TTS",
}


def load_rows(config: DatasetConfig) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with config.meta.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.rstrip("\n")
            if line.endswith("|"):
                line = line[:-1]
            parts = line.split("|", 3)
            if len(parts) != 4:
                raise ValueError(f"{config.meta}:{line_number}: expected four pipe-separated fields")
            item_id, _ref_text, _ref_audio, target_text = parts
            rows.append({"id": item_id, "text": target_text})
    return rows


def load_official_wer(path: Path) -> dict[str, dict[str, object]]:
    metrics: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        next(handle, None)
        for raw_line in handle:
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) != 7:
                continue
            try:
                wer = float(parts[1])
                insertion = float(parts[4])
                deletion = float(parts[5])
                substitution = float(parts[6])
            except ValueError:
                continue
            item_id = Path(parts[0]).stem
            metrics[item_id] = {
                "wer": wer,
                "hypothesis": parts[3],
                "insertion": insertion,
                "deletion": deletion,
                "substitution": substitution,
            }
    return metrics


def load_raw_wer(path: Path) -> dict[str, dict[str, object]]:
    metrics: dict[str, dict[str, object]] = {}
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            parts = raw_line.rstrip("\n").split("\t")
            if len(parts) != 7:
                continue
            try:
                values = [float(parts[index]) for index in (1, 4, 5, 6)]
            except ValueError:
                continue
            metrics[Path(parts[0]).stem] = {
                "wer": values[0],
                "hypothesis": parts[3],
                "insertion": values[1],
                "deletion": values[2],
                "substitution": values[3],
            }
    return metrics


def pinyin_error_rate(reference: str, hypothesis: str) -> float:
    from pypinyin import Style, pinyin

    punctuation = string.punctuation + "，。！？；：、“”‘’（）【】《》…"

    def tokens(text: str) -> tuple[str, ...]:
        normalized = str(text or "").lower().translate(str.maketrans("", "", punctuation))
        values = [char for char in normalized if not char.isspace()]
        pronunciations = pinyin(
            "".join(values),
            style=Style.TONE3,
            heteronym=False,
            neutral_tone_with_five=True,
            errors=lambda value: [[char] for char in value],
        )
        return tuple(value[0] for value in pronunciations)

    reference_tokens = tokens(reference)
    hypothesis_tokens = tokens(hypothesis)
    if not reference_tokens:
        return float(bool(hypothesis_tokens))
    previous = list(range(len(hypothesis_tokens) + 1))
    for row, reference_token in enumerate(reference_tokens, start=1):
        current = [row] + [0] * len(hypothesis_tokens)
        for column, hypothesis_token in enumerate(hypothesis_tokens, start=1):
            current[column] = min(
                previous[column] + 1,
                current[column - 1] + 1,
                previous[column - 1] + (reference_token != hypothesis_token),
            )
        previous = current
    return previous[-1] / len(reference_tokens)


def load_focused_comparison(
    rows: dict[str, list[dict[str, str]]],
    metrics: dict[str, dict[str, dict[str, dict[str, object]]]],
) -> dict[str, object]:
    target_row = next(row for row in rows["hard"] if row["id"] == FOCUSED_ITEM_ID)
    external_metrics_path = FOCUSED_OUTPUT_DIR / "official_wer.raw"
    if not external_metrics_path.is_file():
        raise FileNotFoundError(external_metrics_path)
    external_metrics = load_raw_wer(external_metrics_path)

    items = []
    for model, label in FOCUSED_MODELS.items():
        if model in MODEL_KEYS:
            metric = dict(metrics["hard"][model][FOCUSED_ITEM_ID])
            audio = f"/audio/hard/{model}/{FOCUSED_ITEM_ID}.wav"
        else:
            if model not in external_metrics:
                raise ValueError(f"missing focused comparison metrics for {model}")
            metric = dict(external_metrics[model])
            audio_path = FOCUSED_AUDIO_DIR / f"{model}.wav"
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            audio = f"/audio/external/{model}/{model}.wav"
        metric["tone3_per"] = pinyin_error_rate(target_row["text"], str(metric["hypothesis"]))
        items.append({"model": model, "label": label, "audio": audio, "metrics": metric})
    return {"id": FOCUSED_ITEM_ID, "text": target_row["text"], "items": items}


def validate_inputs() -> tuple[
    dict[str, list[dict[str, str]]],
    dict[str, dict[str, dict[str, dict[str, object]]]],
]:
    loaded: dict[str, list[dict[str, str]]] = {}
    metrics: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    for key, config in DATASETS.items():
        if not config.meta.is_file():
            raise FileNotFoundError(config.meta)
        metrics[key] = {}
        for model, audio_dir in config.audio_dirs.items():
            if not audio_dir.is_dir():
                raise FileNotFoundError(audio_dir)
            official_wer = audio_dir.parent / "official_wer.txt"
            if not official_wer.is_file():
                raise FileNotFoundError(official_wer)
            metrics[key][model] = load_official_wer(official_wer)
        loaded[key] = load_rows(config)
        row_ids = {row["id"] for row in loaded[key]}
        for model, model_metrics in metrics[key].items():
            missing_ids = row_ids - model_metrics.keys()
            if missing_ids:
                raise ValueError(f"{key}/{model}: missing WER metrics for {len(missing_ids)} items")
    if not INDEX_PATH.is_file():
        raise FileNotFoundError(INDEX_PATH)
    return loaded, metrics


class AudioCompareHandler(BaseHTTPRequestHandler):
    server_version = "SeedTTSAudioCompare/1.0"

    @property
    def rows(self) -> dict[str, list[dict[str, str]]]:
        return self.server.rows  # type: ignore[attr-defined]

    @property
    def metrics(self) -> dict[str, dict[str, dict[str, dict[str, object]]]]:
        return self.server.metrics  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_file(INDEX_PATH, "text/html; charset=utf-8")
            return
        if parsed.path == "/api/items":
            self._send_items(parse_qs(parsed.query))
            return
        if parsed.path == "/api/focused-comparison":
            self._send_json(self.server.focused_comparison)  # type: ignore[attr-defined]
            return
        if parsed.path.startswith("/audio/"):
            self._send_audio(parsed.path)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_HEAD(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path.startswith("/audio/"):
            self._send_audio(parsed.path, include_body=False)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def _send_items(self, query: dict[str, list[str]]) -> None:
        dataset = query.get("dataset", ["zh"])[0]
        if dataset not in DATASETS:
            self._send_json({"error": "unknown dataset"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            offset = max(0, int(query.get("offset", ["0"])[0]))
            limit = min(100, max(1, int(query.get("limit", ["30"])[0])))
        except ValueError:
            self._send_json({"error": "offset and limit must be integers"}, HTTPStatus.BAD_REQUEST)
            return

        search = query.get("q", [""])[0].strip().casefold()
        filter_mode = query.get("filter", ["all"])[0]
        if filter_mode == "base_ok_both_wrong":
            filter_mode = "base_ok_all_wrong"
        if filter_mode not in FILTER_MODES:
            self._send_json({"error": "unknown filter"}, HTTPStatus.BAD_REQUEST)
            return

        rows = self.rows[dataset]
        if search:
            rows = [row for row in rows if search in row["id"].casefold() or search in row["text"].casefold()]

        dataset_metrics = self.metrics[dataset]
        summary = self._comparison_summary(rows, dataset_metrics)
        if filter_mode == "base_ok_all_wrong":
            rows = [
                row
                for row in rows
                if float(dataset_metrics["base"][row["id"]]["wer"]) == 0.0
                and all(float(dataset_metrics[model][row["id"]]["wer"]) > 0.0 for model in COMPARISON_MODELS)
            ]
        elif filter_mode != "all":
            model, direction = filter_mode.rsplit("_", 1)
            multiplier = 1 if direction == "improved" else -1
            rows = [
                row
                for row in rows
                if multiplier
                * (
                    float(dataset_metrics["base"][row["id"]]["wer"])
                    - float(dataset_metrics[model][row["id"]]["wer"])
                )
                > 0.0
            ]
            rows.sort(
                key=lambda row: float(dataset_metrics[model][row["id"]]["wer"])
                - float(dataset_metrics["base"][row["id"]]["wer"]),
                reverse=direction == "regressed",
            )

        selected = []
        for row in rows[offset : offset + limit]:
            item = dict(row)
            item["audio"] = {
                model: f"/audio/{dataset}/{model}/{row['id']}.wav"
                for model in MODEL_KEYS
            }
            base_wer = float(dataset_metrics["base"][row["id"]]["wer"])
            item["metrics"] = {}
            for model in MODEL_KEYS:
                metric = dict(dataset_metrics[model][row["id"]])
                metric["delta_wer"] = float(metric["wer"]) - base_wer
                if dataset != "en":
                    metric["tone3_per"] = pinyin_error_rate(row["text"], str(metric["hypothesis"]))
                item["metrics"][model] = metric
            selected.append(item)

        self._send_json(
            {
                "dataset": dataset,
                "label": DATASETS[dataset].label,
                "offset": offset,
                "limit": limit,
                "filter": filter_mode,
                "total": len(rows),
                "summary": summary,
                "items": selected,
            }
        )

    @staticmethod
    def _comparison_summary(
        rows: list[dict[str, str]],
        dataset_metrics: dict[str, dict[str, dict[str, object]]],
    ) -> dict[str, object]:
        result: dict[str, object] = {"sample_count": len(rows), "models": {}}
        model_summary: dict[str, object] = result["models"]  # type: ignore[assignment]
        for model in MODEL_KEYS:
            wers = [float(dataset_metrics[model][row["id"]]["wer"]) for row in rows]
            summary: dict[str, object] = {
                "mean_wer": sum(wers) / len(wers) if wers else 0.0,
            }
            if model != "base":
                deltas = [
                    float(dataset_metrics[model][row["id"]]["wer"])
                    - float(dataset_metrics["base"][row["id"]]["wer"])
                    for row in rows
                ]
                summary.update(
                    {
                        "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
                        "improved": sum(delta < 0.0 for delta in deltas),
                        "equal": sum(delta == 0.0 for delta in deltas),
                        "regressed": sum(delta > 0.0 for delta in deltas),
                    }
                )
            model_summary[model] = summary
        return result

    def _send_audio(self, request_path: str, include_body: bool = True) -> None:
        parts = PurePosixPath(unquote(request_path)).parts
        if len(parts) != 5 or parts[1] != "audio":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        _, _, dataset, model, filename = parts
        if Path(filename).name != filename or not filename.lower().endswith(".wav"):
            self.send_error(HTTPStatus.BAD_REQUEST)
            return

        if dataset == "external":
            if model not in FOCUSED_MODELS or model in MODEL_KEYS or filename != f"{model}.wav":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            audio_path = FOCUSED_AUDIO_DIR / filename
        else:
            if dataset not in DATASETS or model not in DATASETS[dataset].audio_dirs:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            audio_path = DATASETS[dataset].audio_dirs[model] / filename
        if not audio_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        size = audio_path.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        range_header = self.headers.get("Range")
        if range_header:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
            if not match:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                return
            first, last = match.groups()
            if first:
                start = int(first)
                end = int(last) if last else end
            elif last:
                suffix_length = int(last)
                start = max(0, size - suffix_length)
            if start >= size or end < start:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
            status = HTTPStatus.PARTIAL_CONTENT

        content_length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(audio_path.name)[0] or "audio/wav")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "public, max-age=3600")
        self.end_headers()

        if not include_body:
            return
        with audio_path.open("rb") as handle:
            handle.seek(start)
            remaining = content_length
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def _send_file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        if os.environ.get("AUDIO_COMPARE_ACCESS_LOG", "0") == "1":
            super().log_message(fmt, *args)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows, metrics = validate_inputs()
    focused_comparison = load_focused_comparison(rows, metrics)
    server = ThreadingHTTPServer((args.host, args.port), AudioCompareHandler)
    server.rows = rows  # type: ignore[attr-defined]
    server.metrics = metrics  # type: ignore[attr-defined]
    server.focused_comparison = focused_comparison  # type: ignore[attr-defined]
    print(f"Seed-TTS audio comparison: http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
