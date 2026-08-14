"""Deployable V13 goal condition shared by the matched MLP baseline.

The flattened actor input is deliberately byte-for-byte ordered like the
Diffusion V13 condition::

    current_context [105]
    proprio_history [15, 93]  # t-15 .. t-1
    object_history [15, 9]    # t-15 .. t-1

No motion reference, reference phase, world-frame root position, absolute yaw,
base linear velocity, reward, or other simulator-only field enters this term.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from holosoma.managers.observation.base import ObservationTermBase
from holosoma.managers.observation.terms.wbt import (
    _get_motion_command_and_assert_type,
    get_base_ang_vel,
    get_projected_gravity,
)
from holosoma.utils.rotations import quaternion_to_matrix

if TYPE_CHECKING:
    from holosoma.envs.wbt.wbt_manager import WholeBodyTrackingManager


JOINT_DIM = 29
ACTION_DIM = 29
HISTORY_STEPS = 15
PROPRIO_DIM = 93
OBJECT_POSE_DIM = 9
GOAL_DIM = 3
CURRENT_CONTEXT_DIM = 105
FLAT_CONDITION_DIM = 1635
CONTRACT_NAME = "carry_goal_mlp_condition_v13"
DIFFUSION_ACTOR_TRAINABLE_PARAMETERS = 8_712_045
MLP_HIDDEN_DIMS = (2240, 2240)
MLP_MEAN_TRAINABLE_PARAMETERS = 8_749_469
PARAMETER_RELATIVE_ERROR = (
    MLP_MEAN_TRAINABLE_PARAMETERS - DIFFUSION_ACTOR_TRAINABLE_PARAMETERS
) / DIFFUSION_ACTOR_TRAINABLE_PARAMETERS


def _require_tail(name: str, value: torch.Tensor, width: int) -> None:
    if not torch.is_tensor(value) or value.ndim != 2 or value.shape[-1] != width:
        raise ValueError(f"{name} must have shape [batch,{width}]")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")


def _yaw_matrix(quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Return the world-from-base-yaw matrix for normalized XYZW quaternions."""

    quat = torch.nn.functional.normalize(quat_xyzw, dim=-1)
    x, y, z, w = quat.unbind(dim=-1)
    yaw = torch.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y.square() + z.square()),
    )
    cosine, sine = torch.cos(yaw), torch.sin(yaw)
    zero, one = torch.zeros_like(cosine), torch.ones_like(cosine)
    return torch.stack(
        (
            cosine,
            -sine,
            zero,
            sine,
            cosine,
            zero,
            zero,
            zero,
            one,
        ),
        dim=-1,
    ).reshape(-1, 3, 3)


def build_v13_goal_parts(
    *,
    q: torch.Tensor,
    default_q: torch.Tensor,
    qd: torch.Tensor,
    body_ang_vel: torch.Tensor,
    projected_gravity: torch.Tensor,
    previous_action: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_quat_xyzw: torch.Tensor,
    object_pos_w: torch.Tensor,
    object_quat_xyzw: torch.Tensor,
    goal_pos_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the unnormalized 93D proprio, 9D object pose, and 3D goal.

    Object and goal use the current measured base *yaw-only* frame.  Object
    rotation-6D is the first two rows of the local rotation matrix in row-major
    order, matching the V13 diffusion artifact contract.
    """

    batch = q.shape[0]
    for name, value, width in (
        ("q", q, JOINT_DIM),
        ("qd", qd, JOINT_DIM),
        ("body_ang_vel", body_ang_vel, 3),
        ("projected_gravity", projected_gravity, 3),
        ("previous_action", previous_action, ACTION_DIM),
        ("base_pos_w", base_pos_w, 3),
        ("base_quat_xyzw", base_quat_xyzw, 4),
        ("object_pos_w", object_pos_w, 3),
        ("object_quat_xyzw", object_quat_xyzw, 4),
        ("goal_pos_w", goal_pos_w, 3),
    ):
        _require_tail(name, value, width)
        if value.shape[0] != batch:
            raise ValueError("V13 condition tensors must share one batch")
    default_q = torch.as_tensor(default_q, device=q.device, dtype=q.dtype)
    if default_q.shape == (JOINT_DIM,):
        default_q = default_q.unsqueeze(0).expand(batch, -1)
    _require_tail("default_q", default_q, JOINT_DIM)
    if default_q.shape[0] != batch:
        raise ValueError("default_q batch does not match V13 observations")

    dtype = q.dtype
    values = (
        qd,
        body_ang_vel,
        projected_gravity,
        previous_action,
        base_pos_w,
        base_quat_xyzw,
        object_pos_w,
        object_quat_xyzw,
        goal_pos_w,
    )
    if any(value.device != q.device or value.dtype != dtype for value in values):
        raise ValueError("V13 condition tensors must share device and dtype")

    proprio = torch.cat(
        (q - default_q, qd, body_ang_vel, projected_gravity, previous_action),
        dim=-1,
    )
    yaw = _yaw_matrix(base_quat_xyzw)
    yaw_inverse = yaw.transpose(-1, -2)
    object_position = torch.einsum(
        "bij,bj->bi", yaw_inverse, object_pos_w - base_pos_w)
    goal_position = torch.einsum(
        "bij,bj->bi", yaw_inverse, goal_pos_w - base_pos_w)
    object_matrix = quaternion_to_matrix(object_quat_xyzw, w_last=True)
    object_local_matrix = torch.matmul(yaw_inverse, object_matrix)
    object_pose = torch.cat(
        (object_position, object_local_matrix[..., :2, :].reshape(batch, 6)),
        dim=-1,
    )
    if (
        proprio.shape[-1] != PROPRIO_DIM
        or object_pose.shape[-1] != OBJECT_POSE_DIM
        or goal_position.shape[-1] != GOAL_DIM
    ):
        raise AssertionError("V13 goal condition width changed")
    return proprio, object_pose, goal_position


def flatten_v13_goal_condition(
    current_context: torch.Tensor,
    proprio_history: torch.Tensor,
    object_history: torch.Tensor,
) -> torch.Tensor:
    """Flatten typed V13 branches in the registered MLP order."""

    batch = current_context.shape[0]
    expected = {
        "current_context": (batch, CURRENT_CONTEXT_DIM),
        "proprio_history": (batch, HISTORY_STEPS, PROPRIO_DIM),
        "object_history": (batch, HISTORY_STEPS, OBJECT_POSE_DIM),
    }
    actual = {
        "current_context": tuple(current_context.shape),
        "proprio_history": tuple(proprio_history.shape),
        "object_history": tuple(object_history.shape),
    }
    if actual != expected:
        raise ValueError(
            f"V13 condition branch shapes changed: expected={expected}, actual={actual}"
        )
    value = torch.cat(
        (
            current_context,
            proprio_history.reshape(batch, -1),
            object_history.reshape(batch, -1),
        ),
        dim=-1,
    )
    if value.shape != (batch, FLAT_CONDITION_DIM):
        raise AssertionError("V13 flattened MLP condition width changed")
    if not torch.isfinite(value).all():
        raise ValueError("V13 flattened MLP condition is non-finite")
    return value


class V13GoalCondition(ObservationTermBase):
    """Stateful H15 condition with deployment-identical reset padding."""

    output_dim = FLAT_CONDITION_DIM

    def __init__(self, cfg: Any, env: Any):
        super().__init__(cfg, env)
        self._proprio_history: torch.Tensor | None = None
        self._object_history: torch.Tensor | None = None
        self._initialized = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device)

    def _ensure_buffers(self, reference: torch.Tensor) -> None:
        expected_proprio = (self.env.num_envs, HISTORY_STEPS, PROPRIO_DIM)
        expected_object = (self.env.num_envs, HISTORY_STEPS, OBJECT_POSE_DIM)
        if self._proprio_history is None:
            self._proprio_history = torch.zeros(
                expected_proprio, device=reference.device, dtype=reference.dtype)
            self._object_history = torch.zeros(
                expected_object, device=reference.device, dtype=reference.dtype)
        elif (
            self._proprio_history.shape != expected_proprio
            or self._object_history is None
            or self._object_history.shape != expected_object
            or self._proprio_history.device != reference.device
            or self._proprio_history.dtype != reference.dtype
        ):
            raise RuntimeError("V13 goal history buffer contract changed at runtime")

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._initialized.zero_()
            if self._proprio_history is not None:
                self._proprio_history.zero_()
                assert self._object_history is not None
                self._object_history.zero_()
            return
        env_ids = env_ids.to(device=self._initialized.device, dtype=torch.long)
        if not env_ids.numel():
            return
        self._initialized[env_ids] = False
        if self._proprio_history is not None:
            self._proprio_history[env_ids] = 0.0
            assert self._object_history is not None
            self._object_history[env_ids] = 0.0

    def __call__(
        self,
        env: "WholeBodyTrackingManager",
        *,
        modify_history: bool = True,
    ) -> torch.Tensor:
        root = env.simulator.robot_root_states
        motion = _get_motion_command_and_assert_type(env)
        proprio, object_pose, goal_position = build_v13_goal_parts(
            q=env.simulator.dof_pos,
            default_q=env.default_dof_pos,
            qd=env.simulator.dof_vel,
            body_ang_vel=get_base_ang_vel(env),
            projected_gravity=get_projected_gravity(env),
            previous_action=env.action_manager.action,
            base_pos_w=root[:, :3],
            base_quat_xyzw=root[:, 3:7],
            object_pos_w=motion.simulator_object_pos_w,
            object_quat_xyzw=motion.simulator_object_quat_w,
            goal_pos_w=motion.object_target_pos_w,
        )
        self._ensure_buffers(proprio)
        assert self._proprio_history is not None
        assert self._object_history is not None
        uninitialized = ~self._initialized
        proprio_for_output = self._proprio_history
        object_for_output = self._object_history
        if bool(uninitialized.any()):
            # Do not mutate persistent state during dimension queries or
            # bootstrap observations with modify_history=False.
            proprio_for_output = proprio_for_output.clone()
            object_for_output = object_for_output.clone()
            proprio_for_output[uninitialized] = proprio[uninitialized, None, :]
            object_for_output[uninitialized] = object_pose[uninitialized, None, :]

        current_context = torch.cat(
            (proprio, object_pose, goal_position), dim=-1)
        value = flatten_v13_goal_condition(
            current_context, proprio_for_output, object_for_output)

        if modify_history:
            if bool(uninitialized.any()):
                self._proprio_history[uninitialized] = proprio[
                    uninitialized, None, :]
                self._object_history[uninitialized] = object_pose[
                    uninitialized, None, :]
                self._initialized[uninitialized] = True
            self._proprio_history[:, :-1].copy_(
                self._proprio_history[:, 1:].clone())
            self._object_history[:, :-1].copy_(
                self._object_history[:, 1:].clone())
            self._proprio_history[:, -1].copy_(proprio)
            self._object_history[:, -1].copy_(object_pose)
        return value


__all__ = [
    "ACTION_DIM",
    "CONTRACT_NAME",
    "CURRENT_CONTEXT_DIM",
    "DIFFUSION_ACTOR_TRAINABLE_PARAMETERS",
    "FLAT_CONDITION_DIM",
    "GOAL_DIM",
    "HISTORY_STEPS",
    "JOINT_DIM",
    "MLP_HIDDEN_DIMS",
    "MLP_MEAN_TRAINABLE_PARAMETERS",
    "OBJECT_POSE_DIM",
    "PROPRIO_DIM",
    "PARAMETER_RELATIVE_ERROR",
    "V13GoalCondition",
    "build_v13_goal_parts",
    "flatten_v13_goal_condition",
]
