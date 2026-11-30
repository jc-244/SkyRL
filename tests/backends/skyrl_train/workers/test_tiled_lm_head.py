"""Tiled lm-head log-probs match the full-logits computation, values and gradients."""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from skyrl.backends.skyrl_train.workers.model_wrapper import HFModelWrapper
from skyrl.backends.skyrl_train.workers.tiled_lm_head import tiled_lm_head_logprobs

VOCAB = 50
HIDDEN = 16


def _reference(hidden, weight, labels, temperature):
    logits = F.linear(hidden, weight).float() / temperature
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return log_probs.gather(-1, labels[..., None]).squeeze(-1), entropy


@pytest.mark.parametrize("tile_size", [1, 8, 64])
def test_tiled_logprobs_match_full_logits(tile_size):
    torch.manual_seed(0)
    hidden = torch.randn(2, 19, HIDDEN, requires_grad=True)
    weight = torch.randn(VOCAB, HIDDEN, requires_grad=True)
    labels = torch.randint(0, VOCAB, (2, 19))
    upstream = torch.randn(2, 19)

    expected, expected_entropy = _reference(hidden, weight, labels, temperature=0.7)
    (expected * upstream).sum().backward()
    expected_grads = (hidden.grad.clone(), weight.grad.clone())
    hidden.grad, weight.grad = None, None

    actual, entropy = tiled_lm_head_logprobs(
        hidden, weight, labels, temperature=0.7, tile_size=tile_size, compute_entropy=True
    )
    (actual * upstream).sum().backward()

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(entropy, expected_entropy.detach())
    torch.testing.assert_close(hidden.grad, expected_grads[0])
    torch.testing.assert_close(weight.grad, expected_grads[1])


class _TiedLM(nn.Module):
    """Embedding, one hidden layer, and an lm-head tied to the embedding, returning HF-style ``logits``."""

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.body = nn.Linear(HIDDEN, HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        return {"logits": self.lm_head(torch.tanh(self.body(self.embed_tokens(input_ids))))}


def test_wrapper_with_tiles_matches_full_logits():
    torch.manual_seed(0)
    model = _TiedLM()
    full = HFModelWrapper(model, bf16=False)
    tiled = HFModelWrapper(copy.deepcopy(model), bf16=False, lm_head_tile_size=4)
    sequences = torch.randint(0, VOCAB, (2, 11))
    attention_mask = torch.ones_like(sequences)
    attention_mask[1, :3] = 0
    upstream = torch.randn(2, 6)

    results = []
    for wrapper in (full, tiled):
        log_probs, output = wrapper(
            sequences, 6, attention_mask=attention_mask, temperature=0.8, return_output=True, compute_entropy=True,
            entropy_requires_grad=False,
        )
        (log_probs * upstream).sum().backward()
        grads = {name: param.grad for name, param in wrapper.model.named_parameters()}
        results.append((log_probs, output["entropy"] * attention_mask, grads))

    (full_log_probs, full_entropy, full_grads), (tiled_log_probs, tiled_entropy, tiled_grads) = results
    torch.testing.assert_close(tiled_log_probs, full_log_probs)
    torch.testing.assert_close(tiled_entropy, full_entropy)
    assert full_grads.keys() == tiled_grads.keys()
    for name in full_grads:
        torch.testing.assert_close(tiled_grads[name], full_grads[name], msg=name)


def test_tiles_refuse_an_entropy_loss():
    tiled = HFModelWrapper(_TiedLM(), bf16=False, lm_head_tile_size=4)
    sequences = torch.randint(0, VOCAB, (1, 5))
    with pytest.raises(ValueError, match="entropy loss"):
        tiled(sequences, 2, attention_mask=torch.ones_like(sequences), compute_entropy=True, entropy_requires_grad=True)
