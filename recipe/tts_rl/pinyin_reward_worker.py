#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import traceback
from multiprocessing.connection import Listener
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--device_index", type=int, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["REWARD_ASR_BACKEND"] = "qwen3_asr"
    os.environ["ASR_MODEL_PATH"] = args.model_path
    os.environ["ASR_DEVICE_INDEX"] = str(args.device_index)
    os.environ.setdefault("ASR_ATTN_IMPLEMENTATION", "eager")
    from recipe.tts_rl.common import score_pinyin_pairs, score_pinyin_wavs

    socket_path = Path(args.socket)
    socket_path.parent.mkdir(parents=True, exist_ok=True)
    listener = Listener(str(socket_path), family="AF_UNIX")
    try:
        connection = listener.accept()
        with connection:
            while True:
                request = connection.recv()
                if request.get("command") == "close":
                    break
                try:
                    if request.get("command") == "score_many":
                        result = score_pinyin_pairs(
                            request["texts"],
                            request["wavs"],
                            request["sample_rate"],
                            request.get("language"),
                        )
                    else:
                        result = score_pinyin_wavs(
                            request["text"],
                            request["wavs"],
                            request["sample_rate"],
                            request.get("language"),
                        )
                    connection.send({"scores": result.scores, "hypotheses": result.hypotheses})
                except Exception:
                    connection.send({"error": traceback.format_exc()})
    finally:
        listener.close()
        socket_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
