import torch

from recipe.qwen3_tts.aeam_reward_capture import BatchedAEAMCapture


class _FakeAttention(torch.nn.Module):
    def forward(self, weights):
        return None, weights


class _FakeLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _FakeAttention()


class _FakeTalker(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_FakeLayer() for _ in range(4)])


def test_batched_aeam_capture_keeps_rollout_traces_separate_and_trims_lengths():
    talker = _FakeTalker()
    capture = BatchedAEAMCapture(
        talker,
        selected_heads={(3, 0), (3, 1), (3, 13)},
        batch_size=2,
        target_text_span=(1, 4),
    )
    paths = ([0, 1, 2, 2], [2, 1, 0, 0])
    with capture:
        talker.layers[3].self_attn(torch.ones(2, 16, 3, 5))
        for step in range(4):
            weights = torch.full((2, 16, 1, 5), 1e-4)
            for batch_index, path in enumerate(paths):
                weights[batch_index, :, 0, 1 + path[step]] = 1.0
            talker.layers[3].self_attn(weights)

    records = capture.finalize([4, 3])
    assert capture.prefill_calls == 1
    assert {row["rows"] for row in records[0]["heads"]} == {4}
    assert {row["rows"] for row in records[1]["heads"]} == {3}
    assert all(row["endpoint_gap"] < 0.01 for row in records[0]["heads"])
    assert all(row["endpoint_gap"] > 0.99 for row in records[1]["heads"])
