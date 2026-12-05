import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from nets import MAX_PLAYERS, AttentionNet, player_tokens  # noqa: E402


def frame():
    return [
        {"location": [118, 40], "teammate": False, "position": {"name": "Goalkeeper"}},
        {"location": [112, 40], "teammate": False, "position": {"name": "Center Back"}},
        {"location": [104, 30], "teammate": True, "position": {"name": "Center Forward"}},
    ]


def test_player_tokens_offsets_flags_and_mask():
    tokens, mask = player_tokens([108, 40], frame())
    assert mask.sum() == 3 and tokens.shape == (MAX_PLAYERS, 8)
    gk, cb, mate = tokens[:3]
    assert gk[:2] == pytest.approx([1.0, 0.0])          # смещение от бьющего, /10
    assert gk[6] == 1 and gk[7] == 1                     # вратарь, в створе
    assert cb[7] == 1 and cb[6] == 0
    assert mate[5] == 1 and mate[7] == 0                 # партнёр вне створа


def test_attention_net_handles_shot_without_frame():
    t1, m1 = player_tokens([108, 40], frame())
    t2, m2 = player_tokens([108, 40], None)
    net = AttentionNet(n_shot=5).eval()
    with torch.no_grad():
        logit, attn = net(torch.zeros(2, 5), torch.tensor([t1, t2]), torch.tensor([m1, m2]),
                          return_attention=True)
    assert torch.isfinite(logit).all()
    assert attn[1, 0].item() == pytest.approx(1.0)       # без расстановки всё внимание на пустом токене
    assert attn[0, 4:].sum().item() == pytest.approx(0.0)  # пустые слоты не получают внимания
