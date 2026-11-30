"""Log-probs from final hidden states without materializing the full logits.

The lm-head projection and the log-softmax are computed one tile of tokens at a time; the backward pass
recomputes each tile's logits, so neither the ``(tokens, vocab)`` logits nor their gradient are ever held
in full. This follows the tiled lm-head loss in TMAX (``open_instruct.grpo_utils.TiledGRPOLMHeadLoss``,
itself after DeepSpeed's ``TiledFusedLogitsLoss``), applied at the log-prob boundary so that any policy
loss can sit on top of it.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TiledLMHeadCall:
    """What the next forward's lm-head computes: log-probs of ``labels``, and ``entropy`` when asked."""

    labels: torch.Tensor
    temperature: float
    compute_entropy: bool
    entropy: Optional[torch.Tensor] = None


def install_tiled_lm_head(model: nn.Module, tile_size: int) -> None:
    """Make the model's lm-head return the log-probs of the labels set by ``set_tiled_lm_head_call``,
    instead of logits, so ``output["logits"]`` holds per-token log-probs. They are computed inside the
    model's forward, where FSDP2 holds the lm-head weight unsharded."""
    lm_head = model.get_output_embeddings()

    def forward(hidden_states: torch.Tensor) -> torch.Tensor:
        call = lm_head.tiled_lm_head_call
        log_probs, call.entropy = tiled_lm_head_logprobs(
            hidden_states,
            lm_head.weight,
            call.labels,
            temperature=call.temperature,
            tile_size=tile_size,
            compute_entropy=call.compute_entropy,
        )
        return log_probs

    lm_head.forward = forward


def set_tiled_lm_head_call(model: nn.Module, **call) -> TiledLMHeadCall:
    """Set the labels, temperature and entropy request for the next forward of a model with
    ``install_tiled_lm_head``; the returned call holds the entropy afterwards."""
    model.get_output_embeddings().tiled_lm_head_call = TiledLMHeadCall(**call)
    return model.get_output_embeddings().tiled_lm_head_call


def _tile_logits(hidden: torch.Tensor, weight: torch.Tensor, temperature: float) -> torch.Tensor:
    # The projection runs in the model's dtype, as the lm-head does; the softmax runs in fp32.
    return F.linear(hidden, weight).float().div_(temperature)


class _TiledLMHeadLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperature: float,
        tile_size: int,
        compute_entropy: bool,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        hidden_shape = hidden.shape
        # Outputs are allocated in the labels' shape, so they are not views (FSDP2 hooks the root's outputs).
        logprobs = torch.empty(labels.shape, dtype=torch.float32, device=hidden.device)
        entropy = torch.empty(labels.shape, dtype=torch.float32, device=hidden.device) if compute_entropy else None
        hidden = hidden.reshape(-1, hidden.shape[-1])
        labels = labels.reshape(-1)
        for start in range(0, hidden.shape[0], tile_size):
            end = min(start + tile_size, hidden.shape[0])
            logits = _tile_logits(hidden[start:end], weight, temperature)
            log_normalizer = torch.logsumexp(logits, dim=-1)
            logprobs.view(-1)[start:end] = logits.gather(-1, labels[start:end, None]).squeeze(-1) - log_normalizer
            if compute_entropy:
                probs = logits.sub_(log_normalizer[:, None]).exp()
                # H = -sum p log p, with log p = logits - log Z (logits now hold log p).
                entropy.view(-1)[start:end] = -(probs * logits).sum(-1)
        ctx.save_for_backward(hidden, weight, labels)
        ctx.hidden_shape = hidden_shape
        ctx.temperature = temperature
        ctx.tile_size = tile_size
        if entropy is not None:
            ctx.mark_non_differentiable(entropy)
        return logprobs, entropy

    @staticmethod
    def backward(ctx, grad_logprobs: torch.Tensor, grad_entropy: Optional[torch.Tensor]):
        hidden, weight, labels = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device) if ctx.needs_input_grad[1] else None
        grad_logprobs = grad_logprobs.reshape(-1).float()
        for start in range(0, hidden.shape[0], ctx.tile_size):
            end = min(start + ctx.tile_size, hidden.shape[0])
            tile_hidden = hidden[start:end]
            tile_grad = grad_logprobs[start:end, None]
            # d log p(y) / d logits = onehot(y) - softmax(logits), scaled by 1 / temperature.
            grad_logits = torch.softmax(_tile_logits(tile_hidden, weight, ctx.temperature), dim=-1)
            grad_logits.mul_(-tile_grad).scatter_add_(-1, labels[start:end, None], tile_grad)
            grad_logits = grad_logits.div_(ctx.temperature).to(hidden.dtype)
            if grad_hidden is not None:
                grad_hidden[start:end] = grad_logits @ weight
            if grad_weight is not None:
                grad_weight += (grad_logits.t() @ tile_hidden).float()
        if grad_weight is not None:
            grad_weight = grad_weight.to(weight.dtype)
        if grad_hidden is not None:
            grad_hidden = grad_hidden.view(ctx.hidden_shape)
        return grad_hidden, grad_weight, None, None, None, None


def tiled_lm_head_logprobs(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float,
    tile_size: int,
    compute_entropy: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Log-probs of ``labels`` under ``softmax(hidden_states @ weight.T / temperature)``, shaped like
    ``labels``, and the entropy of that distribution when ``compute_entropy`` (without gradient). Both
    are fp32."""
    return _TiledLMHeadLogProbs.apply(hidden_states, weight, labels, temperature, tile_size, compute_entropy)
