"""Verify `advantage_estimator="forkrl_cpu"` per-token CPU advantage passthrough with
`merge_stepwise_output=True` and `zero_variance_filter=True`."""

import pytest

from skyrl.integration.harbor.forkrl_generator import group_trajectories
from skyrl.integration.harbor.harbor_generator import build_step_wise_generator_output
from skyrl.train.generators.base import TrajectoryID
from skyrl.train.generators.utils import merge_stepwise_output
from skyrl.train.utils.trainer_utils import zero_variance_filter


def test_forkrl_cpu_merges_turns_preserving_exact_token_advantages_and_zero_variance_filter():
    result = {
        "schema": "forkrl.group_result/v0",
        "status": "done",
        "group_id": "task1@s0#abc",
        "masked": False,
        "start": {"kind": "s0"},
        "credit_config": {"rule": "sgcd_depgpo", "baseline": "rloo"},
        "rollouts": [
            {
                "trajectory_id": "r0",
                "reward": 1.0,
                "stop_reason": "complete",
                "turns": [
                    {
                        "turn": 1,
                        "prompt_token_ids": [10, 11],
                        "completion_token_ids": [20, 21],
                        "logprobs": [-0.1, -0.2],
                        "advantage": 0.75,
                        "components": {"baseline": 0.75},
                    },
                    {
                        "turn": 2,
                        # prompt = [10, 11] + [20, 21] + obs [90, 91, 92]
                        "prompt_token_ids": [10, 11, 20, 21, 90, 91, 92],
                        "completion_token_ids": [30],
                        "logprobs": [-0.3],
                        "advantage": 0.75,
                        "components": {"baseline": 0.75},
                    },
                ],
            },
            {
                "trajectory_id": "r1",
                "reward": 0.0,
                "stop_reason": "complete",
                "turns": [
                    {
                        "turn": 1,
                        "prompt_token_ids": [10, 11],
                        "completion_token_ids": [40, 41],
                        "logprobs": [-0.4, -0.5],
                        "advantage": -0.25,  # innocent turn floor
                        "components": {"baseline": -0.75, "credit": 0.50},
                    },
                    {
                        "turn": 2,
                        "prompt_token_ids": [10, 11, 40, 41, 95, 96],
                        "completion_token_ids": [50, 51, 52],
                        "logprobs": [-0.6, -0.7, -0.8],
                        "advantage": -1.50,  # culprit turn amplified penalty
                        "components": {"baseline": -0.75, "credit": -0.75},
                    },
                ],
            },
        ],
    }

    tids = [TrajectoryID(instance_id="p1", repetition_id=0), TrajectoryID(instance_id="p1", repetition_id=1)]
    trajs = group_trajectories(result, tids, elapsed=5.0, forkrl_cpu=True)
    step_out = build_step_wise_generator_output(trajs, overlong_filtering=True)
    assert len(step_out["response_ids"]) == 4  # 2 turns * 2 rollouts before merge

    merged = merge_stepwise_output(step_out)
    assert len(merged["response_ids"]) == 2  # merged to 1 sequence per rollout!

    # Rollout 0 (passing): [20, 21] (adv +0.75) + obs [90, 91, 92] (adv 0.0, mask 0) + [30] (adv +0.75)
    assert merged["response_ids"][0] == [20, 21, 90, 91, 92, 30]
    assert merged["loss_masks"][0] == [1, 1, 0, 0, 0, 1]
    assert merged["advantage_adjustments"][0] == pytest.approx([0.75, 0.75, 0.0, 0.0, 0.0, 0.75])
    assert merged["rewards"][0] == 1.0

    # Rollout 1 (failing, non-uniform CPU SGCD+DepGPO advantages!):
    # [40, 41] (adv -0.25) + obs [95, 96] (adv 0.0, mask 0) + [50, 51, 52] (adv -1.50)
    assert merged["response_ids"][1] == [40, 41, 95, 96, 50, 51, 52]
    assert merged["loss_masks"][1] == [1, 1, 0, 0, 1, 1, 1]
    assert merged["advantage_adjustments"][1] == pytest.approx([-0.25, -0.25, 0.0, 0.0, -1.50, -1.50, -1.50])
    assert merged["rewards"][1] == 0.0

    # Zero-variance filter keeps mixed group [1.0, 0.0] and drops all-zero group [0.0, 0.0]
    kept = zero_variance_filter(
        merged["rewards"],
        ["p1", "p1"],
        loss_masks=merged["loss_masks"],
        tol=1e-6,
        reward_valid=merged["reward_valid"],
        is_last_step=merged["is_last_step"],
    )
    assert kept == [0, 1]
    dropped = zero_variance_filter(
        [0.0, 0.0],
        ["p2", "p2"],
        loss_masks=merged["loss_masks"],
        tol=1e-6,
        reward_valid=merged["reward_valid"],
        is_last_step=merged["is_last_step"],
    )
    assert dropped == []


def test_rollout_is_sign_aware_dual_clip_and_geo_mask_without_old_logprobs():
    import torch
    from skyrl.backends.skyrl_train.utils.ppo_utils import rollout_is_policy_loss
    from skyrl.train.config import AlgorithmConfig

    cfg = AlgorithmConfig()
    cfg.policy_loss_type = "rollout_is"
    cfg.eps_clip_low = 0.2
    cfg.eps_clip_high = 0.28
    cfg.clip_ratio_c = 3.0
    cfg.off_policy_correction.sequence_mask_metric = "geometric"
    cfg.off_policy_correction.geo_mask_low = 0.5
    cfg.off_policy_correction.geo_mask_high = 2.0

    # Token 0: positive adv, ratio = exp(0.1) = 1.105 (in [0.8, 1.28] -> active)
    # Token 1: negative culprit adv = -2.0, ratio = exp(0.35) = 1.419 (> 1.28 -> MUST stay active and be penalized!)
    # Token 2: negative culprit adv = -2.0, ratio = exp(1.5) = 4.48 (> 3.0 -> clamped to 3.0!)
    rollout_lp = torch.tensor([[-1.0, -1.0, -2.0]], dtype=torch.float32)
    log_probs = torch.tensor([[-0.9, -0.65, -0.5]], dtype=torch.float32, requires_grad=True)
    advantages = torch.tensor([[1.0, -2.0, -2.0]], dtype=torch.float32)
    loss_mask = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)

    loss, metrics = rollout_is_policy_loss(
        log_probs=log_probs,
        old_log_probs=None,  # skipped redundant pre-step policy forward!
        advantages=advantages,
        config=cfg,
        loss_mask=loss_mask,
        rollout_logprobs=rollout_lp,
    )
    loss.backward()
    grads = log_probs.grad[0].tolist()
    assert grads[0] < 0.0  # positive advantage increases log_prob
    assert grads[1] > 2.8  # stale culprit at r=1.419 is actively pushed DOWN (not zeroed!)
    assert grads[2] == pytest.approx(6.0, rel=1e-3)  # r=4.48 clamped at clip_ratio_c=3.0 -> -(-2.0 * 3.0) = +6.0!
