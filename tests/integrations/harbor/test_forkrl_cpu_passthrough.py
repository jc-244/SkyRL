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
