import pytest
import torch

from verl.utils.qwen3_tts import align_sub_talker_targets


def test_sub_talker_hidden_state_precedes_target_codec_frame():
    hidden_states = torch.arange(5, dtype=torch.float32).reshape(1, 5, 1)
    codec_ids = torch.arange(6 * 16).reshape(1, 6, 16)
    codec_mask = torch.tensor([[False, False, True, True, True, False]])

    aligned_hidden, aligned_codecs = align_sub_talker_targets(hidden_states, codec_ids, codec_mask)

    assert aligned_hidden[:, 0].tolist() == [1.0, 2.0, 3.0]
    assert torch.equal(aligned_codecs, codec_ids[0, 2:5])


def test_sub_talker_alignment_rejects_unshifted_hidden_sequence():
    hidden_states = torch.zeros(1, 6, 4)
    codec_ids = torch.zeros(1, 6, 16, dtype=torch.long)
    codec_mask = torch.ones(1, 6, dtype=torch.bool)

    with pytest.raises(ValueError, match="without its final token"):
        align_sub_talker_targets(hidden_states, codec_ids, codec_mask)
