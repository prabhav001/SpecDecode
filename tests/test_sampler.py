import torch

from specdecode.engine.sampler import logits_to_probs


def _p(logits, t=1.0, k=-1, p=1.0):
    B = logits.shape[0]
    return logits_to_probs(
        logits, torch.full((B,), t), torch.full((B,), k, dtype=torch.long), torch.full((B,), p)
    )


def test_greedy_is_one_hot_argmax():
    x = torch.randn(4, 50)
    probs = _p(x, t=0.0)
    assert torch.equal(probs.argmax(-1), x.argmax(-1)) and torch.allclose(probs.sum(-1), torch.ones(4))
    assert (probs > 0).sum() == 4


def test_temperature_matches_softmax():
    x = torch.randn(3, 40)
    torch.testing.assert_close(_p(x, t=0.7), (x / 0.7).softmax(-1))


def test_top_k_keeps_k():
    x = torch.randn(5, 100)
    probs = _p(x, k=7)
    assert torch.all((probs > 0).sum(-1) == 7)
    top = x.topk(7).indices
    assert torch.all(probs.gather(-1, top) > 0)


def test_top_p_nucleus():
    x = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    torch.testing.assert_close(_p(x, p=0.7), torch.tensor([[0.625, 0.375, 0.0, 0.0]]))
    torch.testing.assert_close(_p(x, p=0.81), torch.tensor([[0.5, 0.3, 0.15, 0.0]]) / 0.95)
    assert _p(x, p=0.01)[0, 0] == 1.0  # always keeps the top token


def test_mixed_rows_and_3d():
    x = torch.randn(2, 3, 30)
    t = torch.tensor([0.0, 1.0])
    probs = logits_to_probs(x, t, torch.tensor([-1, -1]), torch.tensor([1.0, 1.0]))
    assert probs.shape == x.shape
    assert torch.equal(probs[0].argmax(-1), x[0].argmax(-1)) and (probs[0] > 0).sum() == 3
    torch.testing.assert_close(probs[1], x[1].softmax(-1))
