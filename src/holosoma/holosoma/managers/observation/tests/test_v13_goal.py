"""Contracts for the V13 matched direct-action MLP observation and actor."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import holosoma.managers.observation.terms.v13_goal as v13
from holosoma.agents.modules.module_utils import setup_ppo_actor_module
from holosoma.config_types.observation import (
    ObservationManagerCfg,
    ObsGroupCfg,
    ObsTermCfg,
)
from holosoma.config_values.wbt.g1.experiment import g1_29dof_wbt_v13_mlp
from holosoma.managers.observation.manager import ObservationManager


def _identity(batch: int) -> torch.Tensor:
    value = torch.zeros(batch, 4)
    value[:, 3] = 1.0
    return value


def _parts(batch: int = 2, *, step: float = 0.0):
    q = torch.full((batch, 29), step)
    return v13.build_v13_goal_parts(
        q=q,
        default_q=torch.zeros(29),
        qd=q + 0.1,
        body_ang_vel=torch.full((batch, 3), step + 0.2),
        projected_gravity=torch.tensor([[0.0, 0.0, -1.0]]).repeat(batch, 1),
        previous_action=torch.full((batch, 29), step + 0.3),
        base_pos_w=torch.tensor([[1.0, 2.0, 0.8]]).repeat(batch, 1),
        base_quat_xyzw=_identity(batch),
        object_pos_w=torch.tensor([[1.2, 2.1, 0.5]]).repeat(batch, 1),
        object_quat_xyzw=_identity(batch),
        goal_pos_w=torch.tensor([[2.0, 3.0, 0.2]]).repeat(batch, 1),
    )


def test_v13_goal_schema_and_flatten_order() -> None:
    proprio, object_pose, goal = _parts()
    current = torch.cat((proprio, object_pose, goal), dim=-1)
    proprio_history = torch.arange(
        2 * 15 * 93, dtype=torch.float32).reshape(2, 15, 93)
    object_history = torch.arange(
        2 * 15 * 9, dtype=torch.float32).reshape(2, 15, 9)
    flat = v13.flatten_v13_goal_condition(
        current, proprio_history, object_history)

    assert flat.shape == (2, 1635)
    torch.testing.assert_close(flat[:, :105], current)
    torch.testing.assert_close(flat[:, 105:1500], proprio_history.reshape(2, -1))
    torch.testing.assert_close(flat[:, 1500:], object_history.reshape(2, -1))
    assert v13.CONTRACT_NAME == "carry_goal_mlp_condition_v13"


def test_v13_goal_uses_yaw_only_local_frame_and_row_major_rotation6d() -> None:
    half = torch.tensor(0.5 * torch.pi / 2.0)
    yaw_90 = torch.tensor([[0.0, 0.0, torch.sin(half), torch.cos(half)]])
    proprio, object_pose, goal = v13.build_v13_goal_parts(
        q=torch.zeros(1, 29),
        default_q=torch.zeros(29),
        qd=torch.zeros(1, 29),
        body_ang_vel=torch.zeros(1, 3),
        projected_gravity=torch.tensor([[0.0, 0.0, -1.0]]),
        previous_action=torch.zeros(1, 29),
        base_pos_w=torch.zeros(1, 3),
        base_quat_xyzw=yaw_90,
        object_pos_w=torch.tensor([[1.0, 0.0, 0.0]]),
        object_quat_xyzw=yaw_90,
        goal_pos_w=torch.tensor([[0.0, 1.0, 0.0]]),
    )
    assert proprio.shape == (1, 93)
    torch.testing.assert_close(
        object_pose[:, :3], torch.tensor([[0.0, -1.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        goal, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        object_pose[:, 3:],
        torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]),
        atol=1e-6,
        rtol=0,
    )


class _FakeEnv:
    def __init__(self) -> None:
        self.num_envs = 2
        self.device = "cpu"
        self.default_dof_pos = torch.zeros(2, 29)
        self.simulator = SimpleNamespace(
            dof_pos=torch.zeros(2, 29),
            dof_vel=torch.zeros(2, 29),
            robot_root_states=torch.cat(
                (
                    torch.zeros(2, 3),
                    _identity(2),
                    torch.zeros(2, 6),
                ),
                dim=-1,
            ),
        )
        self.base_quat = self.simulator.robot_root_states[:, 3:7]
        self.action_manager = SimpleNamespace(action=torch.zeros(2, 29))


def test_v13_stateful_history_is_previous_15_and_resets_per_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _FakeEnv()
    motion = SimpleNamespace(
        simulator_object_pos_w=torch.zeros(2, 3),
        simulator_object_quat_w=_identity(2),
        object_target_pos_w=torch.ones(2, 3),
    )
    monkeypatch.setattr(v13, "_get_motion_command_and_assert_type", lambda _: motion)
    monkeypatch.setattr(
        v13,
        "get_base_ang_vel",
        lambda runtime: torch.zeros(runtime.num_envs, 3),
    )
    monkeypatch.setattr(
        v13,
        "get_projected_gravity",
        lambda runtime: torch.tensor([[0.0, 0.0, -1.0]]).repeat(
            runtime.num_envs, 1),
    )
    term = v13.V13GoalCondition(SimpleNamespace(), env)

    first = term(env)
    assert first.shape == (2, 1635)
    first_proprio = first[:, :93]
    torch.testing.assert_close(
        first[:, 105:1500].reshape(2, 15, 93),
        first_proprio[:, None].expand(-1, 15, -1),
    )

    env.simulator.dof_pos.fill_(1.0)
    second = term(env)
    # Condition t=1 still contains only the measured reset frame in history.
    torch.testing.assert_close(
        second[:, 105:1500].reshape(2, 15, 93),
        first_proprio[:, None].expand(-1, 15, -1),
    )
    env.simulator.dof_pos.fill_(2.0)
    third = term(env)
    third_history = third[:, 105:1500].reshape(2, 15, 93)
    torch.testing.assert_close(third_history[:, :-1], first_proprio[:, None].expand(-1, 14, -1))
    torch.testing.assert_close(third_history[:, -1, :29], torch.ones(2, 29))

    term.reset(torch.tensor([1]))
    env.simulator.dof_pos[0].fill_(3.0)
    env.simulator.dof_pos[1].fill_(4.0)
    after_reset = term(env)
    reset_history = after_reset[:, 105:1500].reshape(2, 15, 93)
    assert torch.equal(reset_history[1, :, :29], torch.full((15, 29), 4.0))
    # Row zero was not reset and retains its previous measured timeline.
    assert not torch.equal(reset_history[0, :, :29], torch.full((15, 29), 3.0))


def test_v13_observation_manager_dimension_query_does_not_advance_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _FakeEnv()
    motion = SimpleNamespace(
        simulator_object_pos_w=torch.zeros(2, 3),
        simulator_object_quat_w=_identity(2),
        object_target_pos_w=torch.ones(2, 3),
    )
    monkeypatch.setattr(v13, "_get_motion_command_and_assert_type", lambda _: motion)
    monkeypatch.setattr(
        v13,
        "get_base_ang_vel",
        lambda runtime: torch.zeros(runtime.num_envs, 3),
    )
    monkeypatch.setattr(
        v13,
        "get_projected_gravity",
        lambda runtime: torch.tensor([[0.0, 0.0, -1.0]]).repeat(
            runtime.num_envs, 1
        ),
    )
    manager = ObservationManager(
        ObservationManagerCfg(groups={
            "actor_obs": ObsGroupCfg(
                concatenate=True,
                enable_noise=False,
                history_length=1,
                terms={
                    "v13_goal_condition": ObsTermCfg(
                        func=(
                            "holosoma.managers.observation.terms.v13_goal:"
                            "V13GoalCondition"
                        )
                    )
                },
            )
        }),
        env,
        "cpu",
    )
    term = manager._term_instances["actor_obs"]["v13_goal_condition"]
    assert not bool(term._initialized.any())
    assert manager.get_obs_dims() == {"actor_obs": 1635}
    assert not bool(term._initialized.any())

    first = manager.compute_group("actor_obs")
    assert first.shape == (2, 1635)
    assert bool(term._initialized.all())
    history_before = term._proprio_history.clone()
    assert manager.get_obs_dims() == {"actor_obs": 1635}
    torch.testing.assert_close(term._proprio_history, history_before)


def test_v13_mlp_actor_parameter_count_matches_deployed_diffusion() -> None:
    config = g1_29dof_wbt_v13_mlp.algo.config
    actor = setup_ppo_actor_module(
        obs_dim_dict={"actor_obs": 1635, "teacher_obs": 1},
        module_config=config.module_dict.actor,
        num_actions=29,
        init_noise_std=config.init_noise_std,
        device="cpu",
        history_length={"actor_obs": 1, "critic_obs": 1},
    )
    mean_parameters = sum(
        parameter.numel()
        for parameter in actor.actor.parameters()
        if parameter.requires_grad
    )
    assert mean_parameters == v13.MLP_MEAN_TRAINABLE_PARAMETERS
    assert abs(v13.PARAMETER_RELATIVE_ERROR) < 0.05
    assert config.module_dict.actor.layer_config.hidden_dims == [2240, 2240]
    assert config.distill.teacher_hidden_dims == [512, 256, 128]
