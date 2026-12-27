# Tests for the batched sampler: greedy/random mixing, top-k + top-p filtering, draw frequencies,
# and per-request seeds that do not depend on batch mates.
# Run from the repository root: pytest tests/test_sampler.py
import math

import pytest
import torch

from lmforge.engine.request import InferRequest, SamplingParams
from lmforge.engine.sampler import sample

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []) + (["cuda"] if torch.cuda.is_available() else [])


def make_request(i, **params):
    return InferRequest(str(i), [1, 2, 3], sampling_params=SamplingParams(**params))


def logits_from_probs(probs, rows, device):
    return torch.tensor([math.log(p) for p in probs], device=device).repeat(rows, 1)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_batch_shape_and_greedy_rows(device):
    torch.manual_seed(0)
    logits = torch.randn(4, 12, device=device)
    requests = [make_request(0, temperature=1.5, top_k=10, top_p=0.82),
                make_request(1, temperature=0.0, top_k=8, top_p=0.6),
                make_request(2, temperature=0.2, top_k=4, top_p=0.72),
                make_request(3, temperature=0.0)]
    out = sample(logits, requests)
    assert out.shape == (4, 1)
    assert out.dtype == torch.int64
    greedy = logits.argmax(dim=1)
    assert out[1, 0] == greedy[1] and out[3, 0] == greedy[3]
    assert ((out >= 0) & (out < 12)).all()


@pytest.mark.parametrize("device", DEVICES)
def test_all_greedy_is_argmax(device):
    logits = torch.randn(4, 12, device=device)
    out = sample(logits, [make_request(i) for i in range(4)])
    assert out.shape == (4, 1)
    assert torch.equal(out, logits.argmax(dim=1, keepdim=True))


@pytest.mark.parametrize("device", DEVICES)
def test_top_k_one_is_greedy(device):
    torch.manual_seed(0)
    logits = torch.randn(8, 50, device=device)
    out = sample(logits, [make_request(i, temperature=1.0, top_k=1) for i in range(8)])
    assert torch.equal(out, logits.argmax(dim=1, keepdim=True))


def test_draw_frequencies_match_probabilities():
    torch.manual_seed(0)
    probs, n = [0.4, 0.3, 0.2, 0.1], 20_000
    out = sample(logits_from_probs(probs, n, "cpu"), [make_request(i, temperature=1.0) for i in range(n)])
    freqs = torch.bincount(out.view(-1), minlength=4).float() / n
    assert torch.allclose(freqs, torch.tensor(probs), atol=0.015), freqs


def test_top_k_then_top_p_keeps_only_the_top_token():
    # top-k=2 keeps [0.4, 0.3] -> renormalised [0.571, 0.429]; the shifted cumsum of the second is 0.571 > 0.5, so it drops.
    torch.manual_seed(0)
    n = 3000
    out = sample(logits_from_probs([0.4, 0.3, 0.2, 0.1], n, "cpu"),
                 [make_request(i, temperature=1.0, top_k=2, top_p=0.5) for i in range(n)])
    assert (out == 0).all()


def test_top_k_never_returns_tokens_outside_the_top_k():
    torch.manual_seed(0)
    logits = torch.randn(1, 100).repeat(2000, 1)
    allowed = set(logits[0].topk(5).indices.tolist())
    out = sample(logits, [make_request(i, temperature=2.0, top_k=5) for i in range(2000)])
    assert set(out.view(-1).tolist()) <= allowed


def run_seeded(device, seed, steps, logits_per_step, neighbour_params=None):
    """Decode `steps` tokens for one seeded request (top_k=5), optionally next to an unseeded neighbour."""
    seeded = make_request(0, temperature=1.0, top_k=5, seed=seed)
    batch = [seeded] + ([make_request(1, **neighbour_params)] if neighbour_params else [])
    tokens = []
    for step in range(steps):
        logits = logits_per_step[step].to(device).repeat(len(batch), 1)
        tokens.append(sample(logits, batch)[0, 0].item())
    return tokens


@pytest.fixture(scope="module")
def step_logits():
    g = torch.Generator().manual_seed(123)
    return [torch.randn(1, 64, generator=g) for _ in range(20)]


@pytest.mark.parametrize("device", DEVICES)
def test_same_seed_repeats(device, step_logits):
    assert run_seeded(device, 7, 20, step_logits) == run_seeded(device, 7, 20, step_logits)


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_tokens_vary_across_steps(device, step_logits):
    # Guards the test above against a trivial pass, e.g. a generator recreated every step.
    assert len(set(run_seeded(device, 7, 20, step_logits))) > 1


@pytest.mark.parametrize("device", DEVICES)
def test_seed_independent_of_batch_mates(device, step_logits):
    # Alone, max_top_k is 5; next to a top-k-off neighbour it is the whole vocab.
    # The seeded row must produce the same tokens either way.
    alone = run_seeded(device, 7, 20, step_logits)
    torch.manual_seed(999)
    with_neighbour = run_seeded(device, 7, 20, step_logits, neighbour_params={"temperature": 1.0, "top_k": -1})
    assert alone == with_neighbour


@pytest.mark.parametrize("bad", [{"temperature": -0.1}, {"temperature": 2.5}, {"temperature": float("nan")},
                                 {"top_p": 0.0}, {"top_p": 1.5}, {"top_k": 0}, {"top_k": -2}])
def test_invalid_sampling_params_raise(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
