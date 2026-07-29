import os
import re
import string
import sys
from functools import lru_cache

import librosa
import numpy as np
import soundfile as sf


_ASR = None
_ASR_ERROR_REPORTED = False


def _warn_once(message: str):
    global _ASR_ERROR_REPORTED
    if not _ASR_ERROR_REPORTED:
        print(f"[wer_sim_reward] {message}", file=sys.stderr, flush=True)
        _ASR_ERROR_REPORTED = True


def _load_audio(path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(path, always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return wav, sr


def _prepare_wav(wav: np.ndarray, sample_rate: int, target_sr: int = 16000) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if sample_rate != target_sr:
        wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=target_sr)
    return wav


def _mfcc_embedding(wav: np.ndarray, sample_rate: int) -> np.ndarray:
    wav = _prepare_wav(wav, sample_rate, target_sr=16000)
    if wav.size == 0:
        return np.zeros(40, dtype=np.float32)
    wav = wav / max(float(np.max(np.abs(wav))), 1e-6)
    mfcc = librosa.feature.mfcc(y=wav, sr=16000, n_mfcc=20)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)], axis=0)
    return feat.astype(np.float32)


@lru_cache(maxsize=512)
def _ref_embedding(ref_audio: str) -> np.ndarray:
    wav, sr = _load_audio(ref_audio, target_sr=16000)
    return _mfcc_embedding(wav, sr)


def _cosine_score(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    # MFCC cosine is only a proxy. Clamp to [0, 1] so higher is always better.
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def _get_asr():
    global _ASR
    if _ASR is not None:
        return _ASR

    backend = os.environ.get("REWARD_ASR_BACKEND", "none").lower()
    model_path = os.environ.get("ASR_MODEL_PATH", "openai/whisper-small")

    if backend in {"", "none", "off", "false", "0"}:
        _ASR = False
        return _ASR

    try:
        if backend == "faster_whisper":
            from faster_whisper import WhisperModel

            _ASR = ("faster_whisper", WhisperModel(model_path, device=os.environ.get("ASR_DEVICE", "cuda")))
        elif backend == "transformers":
            import torch
            from transformers import pipeline

            device = int(os.environ.get("ASR_DEVICE_INDEX", "0")) if torch.cuda.is_available() else -1
            dtype = torch.float16 if device >= 0 else torch.float32
            _ASR = (
                "transformers",
                pipeline(
                    "automatic-speech-recognition",
                    model=model_path,
                    device=device,
                    torch_dtype=dtype,
                ),
            )
        elif backend == "qwen3_asr":
            import torch
            from qwen_asr import Qwen3ASRModel

            device_index = int(os.environ.get("ASR_DEVICE_INDEX", "0"))
            device = f"cuda:{device_index}" if torch.cuda.is_available() and device_index >= 0 else "cpu"
            dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
            forced_aligner = os.environ.get("ASR_FORCED_ALIGNER_PATH") or None
            forced_aligner_kwargs = None
            if forced_aligner:
                aligner_device = os.environ.get("ASR_FORCED_ALIGNER_DEVICE", "cpu")
                aligner_dtype_name = os.environ.get(
                    "ASR_FORCED_ALIGNER_DTYPE",
                    "bf16" if str(aligner_device).startswith("cuda") else "fp32",
                ).lower()
                aligner_dtypes = {
                    "bf16": torch.bfloat16,
                    "fp16": torch.float16,
                    "fp32": torch.float32,
                }
                if aligner_dtype_name not in aligner_dtypes:
                    raise ValueError(
                        f"unknown ASR_FORCED_ALIGNER_DTYPE={aligner_dtype_name}; "
                        "expected bf16, fp16, or fp32"
                    )
                forced_aligner_kwargs = {
                    "dtype": aligner_dtypes[aligner_dtype_name],
                    "device_map": aligner_device,
                    "attn_implementation": os.environ.get(
                        "ASR_FORCED_ALIGNER_ATTN_IMPLEMENTATION", "eager"
                    ),
                }
            _ASR = (
                "qwen3_asr",
                Qwen3ASRModel.from_pretrained(
                    model_path,
                    forced_aligner=forced_aligner,
                    forced_aligner_kwargs=forced_aligner_kwargs,
                    dtype=dtype,
                    device_map=device,
                    attn_implementation=os.environ.get("ASR_ATTN_IMPLEMENTATION", "eager"),
                    max_inference_batch_size=int(os.environ.get("ASR_BATCH_SIZE", "8")),
                    max_new_tokens=int(os.environ.get("ASR_MAX_NEW_TOKENS", "512")),
                ),
            )
        else:
            raise ValueError(f"unknown REWARD_ASR_BACKEND={backend}")
    except Exception as exc:  # Reward should degrade instead of crashing training.
        if backend == "qwen3_asr":
            raise RuntimeError(f"Qwen3-ASR loading failed: {exc}") from exc
        _warn_once(f"ASR disabled because loading failed: {exc}")
        _ASR = False
    return _ASR


def _transcribe_many(wavs: list[np.ndarray], sample_rate: int, language: str | None = None) -> list[str]:
    asr = _get_asr()
    if not asr:
        return [""] * len(wavs)

    if language in {None, "", "Auto", "auto"}:
        language = os.environ.get("ASR_LANGUAGE") or None

    wavs16 = [_prepare_wav(wav, sample_rate, target_sr=16000) for wav in wavs]
    backend, model = asr
    try:
        if backend == "qwen3_asr":
            language_aliases = {"zh": "Chinese", "zh-cn": "Chinese", "chinese": "Chinese"}
            qwen_language = language_aliases.get(str(language).lower(), language) if language else None
            results = model.transcribe(
                audio=[(wav16, 16000) for wav16 in wavs16],
                language=[qwen_language] * len(wavs16) if qwen_language else None,
            )
            if len(results) != len(wavs16):
                raise RuntimeError(f"Qwen3-ASR returned {len(results)} results for {len(wavs16)} inputs")
            return [str(result.text) for result in results]

        if backend == "faster_whisper":
            texts = []
            for wav16 in wavs16:
                segments, _ = model.transcribe(wav16, language=language)
                texts.append("".join(segment.text for segment in segments))
            return texts

        generate_kwargs = {}
        if language:
            generate_kwargs["language"] = language
        inputs = [{"array": wav16, "sampling_rate": 16000} for wav16 in wavs16]
        results = model(inputs, generate_kwargs=generate_kwargs, batch_size=int(os.environ.get("ASR_BATCH_SIZE", "8")))
        if isinstance(results, dict):
            results = [results]
        return [str(result.get("text", "")) for result in results]
    except Exception as exc:
        if backend == "qwen3_asr":
            raise RuntimeError(f"Qwen3-ASR transcription failed: {exc}") from exc
        _warn_once(f"ASR disabled because transcription failed: {exc}")
        return [""] * len(wavs)


def _transcribe_many_with_timestamps(
    wavs: list[np.ndarray],
    sample_rate: int,
    language: str | None = None,
):
    """Free-transcribe audio, then align each ASR hypothesis to its own waveform."""
    asr = _get_asr()
    if not asr or asr[0] != "qwen3_asr":
        raise RuntimeError("timestamp rewards require REWARD_ASR_BACKEND=qwen3_asr")

    if language in {None, "", "Auto", "auto"}:
        language = os.environ.get("ASR_LANGUAGE") or None
    aliases = {"zh": "Chinese", "zh-cn": "Chinese", "chinese": "Chinese"}
    qwen_language = aliases.get(str(language).lower(), language) if language else None
    wavs16 = [_prepare_wav(wav, sample_rate, target_sr=16000) for wav in wavs]
    _, model = asr
    if model.forced_aligner is None:
        raise RuntimeError("ASR_FORCED_ALIGNER_PATH is required for timestamp rewards")
    try:
        results = model.transcribe(
            audio=[(wav16, 16000) for wav16 in wavs16],
            language=[qwen_language] * len(wavs16) if qwen_language else None,
            return_time_stamps=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Qwen3-ASR timestamp transcription failed: {exc}") from exc
    if len(results) != len(wavs16):
        raise RuntimeError(f"Qwen3-ASR returned {len(results)} results for {len(wavs16)} inputs")
    return results


def _transcribe(wav: np.ndarray, sample_rate: int, language: str | None = None) -> str:
    return _transcribe_many([wav], sample_rate, language=language)[0]


def _normalize_text(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)
    table = str.maketrans("", "", string.punctuation + "，。！？；：、“”‘’（）【】《》…")
    return text.translate(table).strip()


def _tokenize_for_error_rate(text: str) -> list[str]:
    text = _normalize_text(text)
    if not text:
        return []
    if re.search(r"[\u4e00-\u9fff]", text):
        return [ch for ch in text if not ch.isspace()]
    return text.split()


def _edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def _wer_score(reference: str, hypothesis: str) -> float:
    ref_tokens = _tokenize_for_error_rate(reference)
    hyp_tokens = _tokenize_for_error_rate(hypothesis)
    if not ref_tokens:
        return 0.0
    error_rate = _edit_distance(ref_tokens, hyp_tokens) / max(float(len(ref_tokens)), 1.0)
    return float(np.clip(1.0 - error_rate, 0.0, 1.0))


@lru_cache(maxsize=4096)
def _pinyin_tokens(text: str) -> tuple[frozenset[str], ...]:
    try:
        from pypinyin import Style, pinyin
    except ImportError as exc:
        raise RuntimeError(
            "Pinyin reward requires pypinyin; install requirements-qwen3tts-verl.txt in the training environment."
        ) from exc

    tokens = _tokenize_for_error_rate(text)
    values = pinyin(
        "".join(tokens),
        style=Style.TONE3,
        heteronym=False,
        neutral_tone_with_five=True,
        errors=lambda value: [[char] for char in value],
    )
    return tuple(frozenset(value) for value in values)


def _pinyin_edit_distance(a: tuple[frozenset[str], ...], b: tuple[frozenset[str], ...]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, start=1):
            substitution_cost = int(x.isdisjoint(y))
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + substitution_cost)
        prev = cur
    return prev[-1]


def _pinyin_score(reference: str, hypothesis: str) -> float:
    ref_tokens = _pinyin_tokens(reference)
    hyp_tokens = _pinyin_tokens(hypothesis)
    if not ref_tokens:
        return 0.0
    error_rate = _pinyin_edit_distance(ref_tokens, hyp_tokens) / float(len(ref_tokens))
    return float(np.clip(1.0 - error_rate, 0.0, 1.0))


def compute_score(sample, wav, sample_rate, audio_codes) -> float:
    del audio_codes
    if wav is None or len(wav) == 0 or not np.isfinite(wav).all():
        return -1.0

    duration = len(wav) / float(sample_rate)
    min_duration = float(sample.get("min_duration", 0.4))
    max_duration = float(sample.get("max_duration", 20.0))
    if duration < min_duration or duration > max_duration:
        return -1.0

    ref_audio = sample.get("ref_audio")
    if not ref_audio:
        return -1.0

    target_text = sample.get("text") or sample.get("target_text") or ""
    language = sample.get("language", None)
    wer_weight = float(os.environ.get("REWARD_WER_WEIGHT", "0.6"))
    pinyin_weight = float(os.environ.get("REWARD_PINYIN_WEIGHT", "0.0"))
    sim_weight = float(os.environ.get("REWARD_SIM_WEIGHT", "0.4"))

    hyp_text = _transcribe(wav, sample_rate, language=language)
    wer_component = _wer_score(target_text, hyp_text) if hyp_text else 0.0
    pinyin_component = _pinyin_score(target_text, hyp_text) if hyp_text and pinyin_weight > 0.0 else 0.0

    gen_emb = _mfcc_embedding(wav, sample_rate)
    ref_emb = _ref_embedding(ref_audio)
    sim_component = _cosine_score(gen_emb, ref_emb)

    total = max(wer_weight + pinyin_weight + sim_weight, 1e-6)
    return float(
        (wer_weight * wer_component + pinyin_weight * pinyin_component + sim_weight * sim_component) / total
    )


def compute_scores(sample, wavs, sample_rate, audio_codes_list) -> list[float]:
    del audio_codes_list
    if not wavs:
        return []

    ref_audio = sample.get("ref_audio")
    if not ref_audio:
        return [-1.0] * len(wavs)

    target_text = sample.get("text") or sample.get("target_text") or ""
    language = sample.get("language", None)
    hyp_texts = _transcribe_many(wavs, sample_rate, language=language)
    ref_emb = _ref_embedding(ref_audio)
    wer_weight = float(os.environ.get("REWARD_WER_WEIGHT", "0.6"))
    pinyin_weight = float(os.environ.get("REWARD_PINYIN_WEIGHT", "0.0"))
    sim_weight = float(os.environ.get("REWARD_SIM_WEIGHT", "0.4"))
    total = max(wer_weight + pinyin_weight + sim_weight, 1e-6)

    scores = []
    for wav, hyp_text in zip(wavs, hyp_texts):
        if wav is None or len(wav) == 0 or not np.isfinite(wav).all():
            scores.append(-1.0)
            continue
        duration = len(wav) / float(sample_rate)
        min_duration = float(sample.get("min_duration", 0.4))
        max_duration = float(sample.get("max_duration", 20.0))
        if duration < min_duration or duration > max_duration:
            scores.append(-1.0)
            continue
        wer_component = _wer_score(target_text, hyp_text) if hyp_text else 0.0
        pinyin_component = _pinyin_score(target_text, hyp_text) if hyp_text and pinyin_weight > 0.0 else 0.0
        sim_component = _cosine_score(_mfcc_embedding(wav, sample_rate), ref_emb)
        scores.append(
            float(
                (wer_weight * wer_component + pinyin_weight * pinyin_component + sim_weight * sim_component)
                / total
            )
        )
    return scores
