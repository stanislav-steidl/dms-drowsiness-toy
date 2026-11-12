import torch

from dms.model import build_model


def test_output_shape():
    model = build_model().eval()
    assert model(torch.zeros(4, 1, 32, 32)).shape == (4, 1)


def test_eval_mode_is_deterministic():
    model = build_model().eval()
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
