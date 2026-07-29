import numpy as np
import torch

from phase0_attention.aci_metrics import aci_dp_path
from phase1_aci.controller import ACIController, OnlineAlignmentState, incremental_dp_costs


def test_incremental_dp_matches_full_paper_recurrence():
    centers = np.array([0.2, 0.9, 1.8, 2.1, 3.2], dtype=np.float64)
    costs = None
    online = []
    for center in centers:
        costs = incremental_dp_costs(costs, center, text_tokens=4)
        online.append(int(np.argmin(costs)))
    full, _loss = aci_dp_path(centers, text_tokens=4, require_end=False)
    assert online[-1] == int(full[-1])
    assert np.all(np.diff(online) >= 0)
    assert np.all(np.diff(online) <= 1)


def test_online_argmax_and_dp_states_are_independent():
    argmax = OnlineAlignmentState(text_tokens=4, strategy="argmax")
    dp = OnlineAlignmentState(text_tokens=4, strategy="dp")
    row = torch.tensor([0.1, 0.2, 0.6, 0.1])
    argmax.update(row)
    dp.update(row)
    assert argmax.alignment_positions == [2]
    assert dp.alignment_positions == [0]


class _DummyConfig:
    num_attention_heads = 4


class _DummyAttention(torch.nn.Module):
    pass


class _DummyLayer:
    def __init__(self):
        self.self_attn = _DummyAttention()


class _DummyModel:
    def __init__(self):
        self.config = _DummyConfig()
        self.layers = [_DummyLayer()]


def test_cmask_only_changes_selected_heads_and_last_query():
    model = _DummyModel()
    controller = ACIController(
        model,
        selected_heads={(0, 1), (0, 3)},
        strategy="dp",
        rho=2,
    )
    controller.reset((2, 7))
    base = torch.zeros((1, 1, 3, 9), dtype=torch.float32)
    args, kwargs = controller._pre_hook(0)(
        model.layers[0].self_attn,
        (),
        {"hidden_states": torch.zeros((1, 3, 8)), "attention_mask": base},
    )
    constrained = kwargs["attention_mask"]
    assert args == ()
    assert constrained.shape == (1, 4, 3, 9)
    assert torch.equal(constrained[0, 0], torch.zeros((3, 9)))
    assert torch.equal(constrained[0, 2], torch.zeros((3, 9)))
    assert torch.equal(constrained[0, 1, :-1], torch.zeros((2, 9)))
    assert torch.equal(constrained[0, 3, :-1], torch.zeros((2, 9)))
    assert constrained[0, 1, -1, 2:4].eq(0).all()
    assert constrained[0, 1, -1, 4:7].lt(-1e20).all()
    assert constrained[0, 3, -1, 2:4].eq(0).all()
    assert constrained[0, 3, -1, 4:7].lt(-1e20).all()


def test_none_strategy_leaves_mask_object_unchanged():
    model = _DummyModel()
    controller = ACIController(model, selected_heads={(0, 1)}, strategy="none", rho=2)
    controller.reset((2, 7))
    base = torch.zeros((1, 1, 1, 9), dtype=torch.float32)
    _args, kwargs = controller._pre_hook(0)(
        model.layers[0].self_attn,
        (),
        {"hidden_states": torch.zeros((1, 1, 8)), "attention_mask": base},
    )
    assert kwargs["attention_mask"] is base


def test_median_ensemble_uses_shared_voted_center():
    model = _DummyModel()
    controller = ACIController(
        model,
        selected_heads={(0, 0), (0, 1), (0, 3)},
        strategy="dp",
        rho=1,
        ensemble="median",
    )
    controller.reset((2, 7))
    controller.states[(0, 0)].alignment_positions.append(0)
    controller.states[(0, 1)].alignment_positions.append(3)
    controller.states[(0, 3)].alignment_positions.append(4)
    base = torch.zeros((1, 1, 1, 9), dtype=torch.float32)

    _args, kwargs = controller._pre_hook(0)(
        model.layers[0].self_attn,
        (),
        {"hidden_states": torch.zeros((1, 1, 8)), "attention_mask": base},
    )

    constrained = kwargs["attention_mask"]
    # Median relative center 3 maps to absolute text token 5. With rho=1,
    # only that position remains available on all three selected heads.
    for head in (0, 1, 3):
        assert constrained[0, head, -1, 5] == 0
        assert constrained[0, head, -1, 2:5].lt(-1e20).all()
        assert constrained[0, head, -1, 6:7].lt(-1e20).all()
        assert controller.states[(0, head)].mask_centers == [3]
    assert torch.equal(constrained[0, 2], torch.zeros((1, 9)))


def test_median_ensemble_rejects_cross_layer_heads():
    model = _DummyModel()
    model.layers.append(_DummyLayer())
    try:
        ACIController(
            model,
            selected_heads={(0, 0), (1, 1)},
            strategy="dp",
            rho=2,
            ensemble="median",
        )
    except ValueError as error:
        assert "one layer" in str(error)
    else:
        raise AssertionError("cross-layer median ensemble must be rejected")
