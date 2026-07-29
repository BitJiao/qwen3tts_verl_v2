import json

from recipe.qwen3_tts.seedtts_metrics import calculate_error, evaluate, load_eval_items


def test_chinese_homophone_diagnostics():
    metrics = calculate_error("今天", "津天", "zh")

    assert metrics["error_rate"] == 0.5
    assert metrics["pinyin_error_rate"] == 0.0
    assert metrics["homophone_substitutions"] == 1


def test_chinese_polyphonic_homophone_diagnostics():
    metrics = calculate_error("简单地说", "简单的说", "zh")

    assert metrics["error_rate"] == 0.25
    assert metrics["pinyin_error_rate"] == 0.0
    assert metrics["homophone_substitutions"] == 1
    assert metrics["substitution_pairs"] == [{"reference": "地", "hypothesis": "的", "pinyin": "de/di"}]


def test_cached_transcripts_include_ground_truth_asr_floor(tmp_path):
    dataset = tmp_path / "zh"
    generated = tmp_path / "generated"
    (dataset / "prompt-wavs").mkdir(parents=True)
    (dataset / "wavs").mkdir()
    generated.mkdir()
    (dataset / "prompt-wavs" / "ref.wav").touch()
    (dataset / "wavs" / "utt.wav").touch()
    (generated / "utt.wav").touch()
    meta = dataset / "meta.lst"
    meta.write_text("utt|参考|prompt-wavs/ref.wav|今天\n", encoding="utf-8")
    transcripts = tmp_path / "transcripts.jsonl"
    transcripts.write_text(
        "\n".join(
            [
                json.dumps({"utt_id": "utt", "source": "generated", "hypothesis": "津天"}, ensure_ascii=False),
                json.dumps({"utt_id": "utt", "source": "ground_truth", "hypothesis": "今天"}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    items = load_eval_items(str(meta), str(generated))
    summary = evaluate(items, None, "zh", str(tmp_path / "metrics"), True, str(transcripts))

    assert summary["generated"]["mean_utterance_error_rate"] == 0.5
    assert summary["ground_truth_asr_floor"]["mean_utterance_error_rate"] == 0.0
    assert summary["paired_asr_floor_samples"] == 1
    assert summary["generated_minus_asr_floor"] == 0.5
