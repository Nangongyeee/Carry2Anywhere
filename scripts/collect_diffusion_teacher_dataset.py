#!/usr/bin/env python3
"""Collect successful teacher rollouts for diffusion-policy training."""

from __future__ import annotations

import argparse
import dataclasses
import json
import traceback
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from loguru import logger

from holosoma.agents.base_algo.base_algo import BaseAlgo
from holosoma.config_types.command import MotionConfig, NoiseToInitialPoseConfig
from holosoma.config_types.experiment import ExperimentConfig
from holosoma.utils.eval_utils import CheckpointConfig, load_checkpoint, load_saved_experiment_config
from holosoma.utils.experiment_paths import get_experiment_dir, get_timestamp
from holosoma.utils.helpers import get_class
from holosoma.utils.rotations import quaternion_to_matrix
from holosoma.utils.rotations import quat_inverse, quat_mul, quat_rotate_inverse, yaw_quat
from holosoma.utils.safe_torch_import import torch
from holosoma.utils.sim_utils import close_simulation_app, setup_simulation_environment


def parse_vec3(text: str) -> list[float]:
    values = [float(x.strip()) for x in text.split(",")]
    if len(values) != 3:
        raise argparse.ArgumentTypeError(f"Expected three comma-separated floats, got: {text}")
    return values


def parse_int_range(text: str | None) -> list[int] | None:
    if text is None or text == "":
        return None
    values = [int(x.strip()) for x in text.split(",")]
    if len(values) != 2:
        raise argparse.ArgumentTypeError(f"Expected min,max, got: {text}")
    if values[1] < values[0]:
        raise argparse.ArgumentTypeError(f"Range max must be >= min, got: {text}")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/Teacher/model_177999.pt")
    parser.add_argument("--output-dir", default="datasets/diffusion_teacher_rollouts")
    parser.add_argument("--motion-dir", default="src/holosoma/holosoma/motions")
    parser.add_argument("--motion-glob", default="*_largebox_*_mj_w_obj.npz")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--target-episodes", type=int, default=230)
    parser.add_argument("--max-total-steps", type=int, default=250000)
    parser.add_argument("--min-episode-steps", type=int, default=50)
    parser.add_argument("--success-radius", type=float, default=0.35)
    parser.add_argument("--success-axis", choices=["xy", "xyz"], default="xy")
    parser.add_argument("--success-hold-steps", type=int, default=5)
    parser.add_argument("--success-min-displacement", type=float, default=0.25)
    parser.add_argument("--success-min-progress", type=float, default=0.25)
    # Task-completion gates: the episode is only a success once the box has been PUT DOWN
    # (not still held in the air), has come to REST, and the robot has RECOVERED to a
    # standing posture. The reference clips satisfy all three at their end, so this is
    # learnable. Reference end state: box_z ~= 0.185 m, box_vel ~= 0, pelvis_z ~= 0.77 m.
    parser.add_argument("--require-box-placed", action=argparse.BooleanOptionalAction, default=True,
                        help="Require the box to be set down (low height + low speed) before success.")
    parser.add_argument("--box-placed-height", type=float, default=0.30,
                        help="Box center height (m) below which it counts as placed (start ~0.185).")
    parser.add_argument("--box-placed-speed", type=float, default=0.20,
                        help="Box linear speed (m/s) below which it counts as at rest.")
    parser.add_argument("--require-robot-standing", action=argparse.BooleanOptionalAction, default=True,
                        help="Require the robot to recover to a standing posture before success.")
    parser.add_argument("--stand-pelvis-height", type=float, default=0.68,
                        help="Robot pelvis/root height (m) above which it counts as standing.")
    parser.add_argument("--stand-base-speed", type=float, default=0.40,
                        help="Robot base linear speed (m/s) below which it counts as settled.")
    parser.add_argument("--complete-hold-steps", type=int, default=5,
                        help="Consecutive steps the full completion condition must hold.")
    parser.add_argument("--episode-length-s", type=float, default=100000.0)
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task-description", default="carry the box to the target position")
    parser.add_argument("--policy-kind", default="teacher")
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--dof-pos-noise", type=float, default=0.1)
    parser.add_argument("--root-pos-noise", type=parse_vec3, default=[0.05, 0.05, 0.01])
    parser.add_argument("--root-rot-noise", type=parse_vec3, default=[0.1, 0.1, 0.2])
    parser.add_argument("--root-lin-vel-noise", type=parse_vec3, default=[0.1, 0.1, 0.05])
    parser.add_argument("--root-ang-vel-noise", type=parse_vec3, default=[0.1, 0.1, 0.1])
    parser.add_argument("--object-pos-noise", type=parse_vec3, default=[0.05, 0.05, 0.0])
    parser.add_argument("--eval-start-timestep-range", type=parse_int_range, default=None)
    parser.add_argument("--randomize-target", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--target-margin", type=float, default=0.0)
    parser.add_argument("--target-jitter", type=parse_vec3, default=[0.0, 0.0, 0.0])
    parser.add_argument("--overwrite", action="store_true")
    return parser


def as_motion_config(value: Any) -> MotionConfig:
    if isinstance(value, MotionConfig):
        return value
    return MotionConfig(**value)


def resolve_holosoma_asset_root(asset_root: str) -> Path:
    if asset_root.startswith("@holosoma/"):
        return Path(asset_root.replace("@holosoma", "src/holosoma/holosoma")).resolve()
    return Path(asset_root).resolve()


def remove_mesh_geometry_for_isaacsim(source_urdf: Path, generated_urdf: Path) -> None:
    tree = ET.parse(source_urdf)
    root = tree.getroot()
    hand_links_missing_collision: list[ET.Element] = []

    for link in root.findall("link"):
        for visual in list(link.findall("visual")):
            link.remove(visual)

        for collision in list(link.findall("collision")):
            if collision.find(".//mesh") is not None:
                link.remove(collision)
                if link.attrib.get("name") in {"left_sphere_hand_link", "right_sphere_hand_link"}:
                    hand_links_missing_collision.append(link)

    for link in hand_links_missing_collision:
        collision = ET.SubElement(link, "collision", {"name": f"{link.attrib['name']}_sphere_collision"})
        ET.SubElement(collision, "origin", {"xyz": "0 0 0.031", "rpy": "0 0 0"})
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "sphere", {"radius": "0.04"})

    ET.indent(tree, space="    ")
    generated_urdf.parent.mkdir(parents=True, exist_ok=True)
    tree.write(generated_urdf, encoding="utf-8", xml_declaration=True)


def make_isaacsim_safe_urdf(asset_root: str, urdf_file: str) -> tuple[str, str]:
    source_asset_root = resolve_holosoma_asset_root(asset_root)
    source_urdf = source_asset_root / urdf_file
    if not source_urdf.exists():
        raise FileNotFoundError(f"Robot URDF not found: {source_urdf}")

    generated_root = Path("/tmp/carry2anywhere_isaacsim_assets")
    generated_urdf = generated_root / urdf_file.replace(".urdf", "_mesh_free.urdf")
    remove_mesh_geometry_for_isaacsim(source_urdf, generated_urdf)

    generated_asset_root = str(generated_root)
    generated_urdf_file = str(generated_urdf.relative_to(generated_root))
    return generated_asset_root, generated_urdf_file


def configure_eval(saved_cfg: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    cfg = saved_cfg.get_eval_config()
    if cfg.command is None:
        raise ValueError("Checkpoint config has no command manager config.")

    setup_terms = dict(cfg.command.setup_terms)
    motion_term = setup_terms.get("motion_command")
    if motion_term is None:
        raise ValueError("Command manager has no 'motion_command' setup term.")

    params = dict(motion_term.params)
    motion_cfg = as_motion_config(params["motion_config"])
    noise_cfg = NoiseToInitialPoseConfig(
        overall_noise_scale=args.noise_scale,
        dof_pos=args.dof_pos_noise,
        root_pos=args.root_pos_noise,
        root_rot=args.root_rot_noise,
        root_lin_vel=args.root_lin_vel_noise,
        root_ang_vel=args.root_ang_vel_noise,
        object_pos=args.object_pos_noise,
    )
    motion_cfg = dataclasses.replace(
        motion_cfg,
        motion_file=motion_cfg.motion_file,
        motion_files=None,
        motion_dir=args.motion_dir,
        motion_glob=args.motion_glob,
        eval_motion_id=-1,
        eval_start_timestep_range=args.eval_start_timestep_range,
        noise_to_initial_pose=noise_cfg,
    )
    params["motion_config"] = motion_cfg
    setup_terms["motion_command"] = dataclasses.replace(motion_term, params=params)

    command_cfg = dataclasses.replace(cfg.command, setup_terms=setup_terms)
    algo_cfg = cfg.algo
    algo_config = getattr(algo_cfg, "config", None)
    distill_cfg = getattr(algo_config, "distill", None)
    if distill_cfg is not None and getattr(distill_cfg, "enabled", False):
        logger.info("Disabling PPO distill teacher setup during dataset collection.")
        algo_cfg = dataclasses.replace(
            algo_cfg,
            config=dataclasses.replace(
                algo_config,
                distill=dataclasses.replace(distill_cfg, enabled=False),
            ),
        )
    training_cfg = dataclasses.replace(
        cfg.training,
        headless=args.headless,
        num_envs=args.num_envs,
        seed=args.seed,
        export_onnx=False,
    )
    simulator_cfg = dataclasses.replace(
        cfg.simulator,
        config=dataclasses.replace(
            cfg.simulator.config,
            sim=dataclasses.replace(cfg.simulator.config.sim, max_episode_length_s=args.episode_length_s),
        ),
    )
    robot_cfg = cfg.robot
    if robot_cfg.asset.urdf_file.endswith("main_mesh_collision_halfspherehand.urdf"):
        generated_asset_root, generated_urdf_file = make_isaacsim_safe_urdf(
            robot_cfg.asset.asset_root,
            robot_cfg.asset.urdf_file,
        )
        logger.info(
            "Using generated mesh-free URDF to avoid IsaacSim mesh conversion bug: {}/{}",
            generated_asset_root,
            generated_urdf_file,
        )
        robot_cfg = dataclasses.replace(
            robot_cfg,
            asset=dataclasses.replace(
                robot_cfg.asset,
                asset_root=generated_asset_root,
                urdf_file=generated_urdf_file,
                usd_file=None,
            ),
        )
    return dataclasses.replace(
        cfg,
        algo=algo_cfg,
        command=command_cfg,
        training=training_cfg,
        simulator=simulator_cfg,
        robot=robot_cfg,
    )


def setup_algo(cfg: ExperimentConfig, checkpoint: str, env: Any, device: str) -> BaseAlgo:
    log_dir = get_experiment_dir(cfg.logger, cfg.training, get_timestamp(), task_name="collect_diffusion")
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = load_checkpoint(checkpoint, str(log_dir))
    algo_class = get_class(cfg.algo._target_)
    algo: BaseAlgo = algo_class(
        device=device,
        env=env,
        config=cfg.algo.config,
        log_dir=str(log_dir),
        multi_gpu_cfg=None,
    )
    algo.setup()
    algo.load(str(checkpoint_path))
    algo.actor.eval()
    env.set_is_evaluating()
    return algo


def tensor_to_np(tensor: torch.Tensor, env_id: int) -> np.ndarray:
    return tensor[env_id].detach().cpu().numpy()


def quat_to_rot6d_xyzw(quat_xyzw: torch.Tensor) -> torch.Tensor:
    mat = quaternion_to_matrix(quat_xyzw, w_last=True)
    return mat[..., :2].reshape(quat_xyzw.shape[0], 6)


def local_pos_from_root_yaw(root_pos_w: torch.Tensor, root_quat_w: torch.Tensor, pos_w: torch.Tensor) -> torch.Tensor:
    root_yaw = yaw_quat(root_quat_w, w_last=True)
    return quat_rotate_inverse(root_yaw, pos_w - root_pos_w, w_last=True)


def local_quat_from_root_yaw(root_quat_w: torch.Tensor, quat_w: torch.Tensor) -> torch.Tensor:
    root_yaw = yaw_quat(root_quat_w, w_last=True)
    return quat_mul(quat_inverse(root_yaw, w_last=True), quat_w, w_last=True)


def get_motion_command(env: Any) -> Any:
    motion_command = env.command_manager.get_state("motion_command")
    if motion_command is None:
        raise RuntimeError("motion_command is not available.")
    return motion_command


def distance_to_target(env: Any) -> tuple[torch.Tensor, torch.Tensor]:
    motion_command = get_motion_command(env)
    target_pos_w = getattr(env, "_collector_target_pos_w", motion_command.object_target_pos_w)
    delta = motion_command.simulator_object_pos_w - target_pos_w
    dist_xy = torch.linalg.norm(delta[:, :2], dim=-1)
    dist_xyz = torch.linalg.norm(delta, dim=-1)
    return dist_xy, dist_xyz


def init_success_baselines(
    env: Any,
    args: argparse.Namespace,
    env_ids: torch.Tensor | None = None,
) -> None:
    motion_command = get_motion_command(env)
    target_pos_w = getattr(env, "_collector_target_pos_w", motion_command.object_target_pos_w)
    obj_pos_w = motion_command.simulator_object_pos_w
    delta = obj_pos_w - target_pos_w
    dist = torch.linalg.norm(delta[:, :2], dim=-1) if args.success_axis == "xy" else torch.linalg.norm(delta, dim=-1)

    if not hasattr(env, "_collector_start_obj_pos_w"):
        env._collector_start_obj_pos_w = obj_pos_w.clone()
        env._collector_start_distance = dist.clone()
    if env_ids is None:
        env._collector_start_obj_pos_w = obj_pos_w.clone()
        env._collector_start_distance = dist.clone()
        return
    if env_ids.numel() == 0:
        return
    env._collector_start_obj_pos_w[env_ids] = obj_pos_w[env_ids].clone()
    env._collector_start_distance[env_ids] = dist[env_ids].clone()


def success_motion_metrics(env: Any, args: argparse.Namespace, current_dist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    motion_command = get_motion_command(env)
    obj_pos_w = motion_command.simulator_object_pos_w
    start_obj_pos_w = env._collector_start_obj_pos_w
    displacement_delta = obj_pos_w - start_obj_pos_w
    if args.success_axis == "xy":
        displacement = torch.linalg.norm(displacement_delta[:, :2], dim=-1)
    else:
        displacement = torch.linalg.norm(displacement_delta, dim=-1)
    progress = env._collector_start_distance - current_dist
    return displacement, progress


def task_completion_mask(env: Any, args: argparse.Namespace) -> torch.Tensor:
    """Per-env boolean: box put down + at rest + robot standing (this step only).

    Uses simulator world-frame state so it reflects the real rollout, not the
    reference. Gates are toggled by --require-box-placed / --require-robot-standing.
    """
    motion_command = get_motion_command(env)
    ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    if args.require_box_placed:
        box_z = motion_command.simulator_object_pos_w[:, 2]
        box_speed = torch.linalg.norm(motion_command.simulator_object_lin_vel_w, dim=-1)
        ok &= box_z <= args.box_placed_height
        ok &= box_speed <= args.box_placed_speed

    if args.require_robot_standing:
        root_state = env.simulator.robot_root_states
        pelvis_z = root_state[:, 2]
        base_speed = torch.linalg.norm(root_state[:, 7:10], dim=-1)
        ok &= pelvis_z >= args.stand_pelvis_height
        ok &= base_speed <= args.stand_base_speed

    return ok


def compute_motion_target_bounds(args: argparse.Namespace, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    targets: list[np.ndarray] = []
    for path in sorted(Path(args.motion_dir).glob(args.motion_glob)):
        with np.load(path, allow_pickle=False) as data:
            if "object_pos_w" in data:
                targets.append(np.asarray(data["object_pos_w"][-1, :3], dtype=np.float32))
    if not targets:
        raise FileNotFoundError(f"No object_pos_w targets found in {args.motion_dir} with glob {args.motion_glob}")
    target_array = np.stack(targets, axis=0)
    target_min = torch.tensor(target_array.min(axis=0), device=device, dtype=torch.float32)
    target_max = torch.tensor(target_array.max(axis=0), device=device, dtype=torch.float32)
    margin = torch.tensor([args.target_margin, args.target_margin, 0.0], device=device, dtype=torch.float32)
    return target_min - margin, target_max + margin


def refresh_collector_targets(
    env: Any,
    args: argparse.Namespace,
    env_ids: torch.Tensor | None = None,
) -> None:
    motion_command = get_motion_command(env)
    if not hasattr(env, "_collector_target_pos_w"):
        env._collector_target_pos_w = motion_command.object_target_pos_w.clone()

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    if not args.randomize_target:
        env._collector_target_pos_w[env_ids] = motion_command.object_target_pos_w[env_ids].clone()
        return

    # Near-endpoint jitter. This is a whole-body *tracking* policy: it carries the box to
    # its own reference clip endpoint and does not re-plan toward far goals. Sampling a
    # target across the global motion bbox is therefore almost never reachable (empirically
    # 0 successes). Instead we jitter around each env's own reference endpoint so the goal
    # stays reachable while still giving the diffusion dataset some target diversity.
    ref_target_w = motion_command.object_target_pos_w[env_ids].clone()
    jitter = torch.tensor(args.target_jitter, device=env.device, dtype=torch.float32)
    if torch.any(jitter > 0):
        ref_target_w = ref_target_w + (torch.rand_like(ref_target_w) * 2.0 - 1.0) * jitter.unsqueeze(0)
    env._collector_target_pos_w[env_ids] = ref_target_w
    # Route the jittered goal into the command term so the policy's target observation
    # (obj_target_pos_b / obj_target_pos_real_b) actually reflects the perturbed target.
    motion_command.set_object_target_override(ref_target_w, env_ids)


def make_snapshot(
    env: Any,
    obs_dict: dict[str, torch.Tensor],
    actions: torch.Tensor,
    actor_obs_keys: list[str],
) -> dict[str, np.ndarray]:
    motion_command = get_motion_command(env)
    target_pos_w = getattr(env, "_collector_target_pos_w", motion_command.object_target_pos_w)
    root_state = env.simulator.robot_root_states[:, :].clone()
    root_pos_w = root_state[:, :3]
    root_quat_w = root_state[:, 3:7]
    root_lin_vel_w = root_state[:, 7:10]
    root_ang_vel_w = root_state[:, 10:13]

    gravity_w = torch.zeros(env.num_envs, 3, device=env.device)
    gravity_w[:, 2] = -1.0
    base_lin_vel_b = quat_rotate_inverse(root_quat_w, root_lin_vel_w, w_last=True)
    base_ang_vel_b = quat_rotate_inverse(root_quat_w, root_ang_vel_w, w_last=True)
    projected_gravity_b = quat_rotate_inverse(root_quat_w, gravity_w, w_last=True)
    prev_action = env.action_manager.prev_action.detach().clone()

    obj_pos_w = motion_command.simulator_object_pos_w
    obj_quat_w = motion_command.simulator_object_quat_w
    obj_pos_b = local_pos_from_root_yaw(root_pos_w, root_quat_w, obj_pos_w)
    obj_quat_b = local_quat_from_root_yaw(root_quat_w, obj_quat_w)

    obj_ref_pos_w = motion_command.object_pos_w
    obj_ref_quat_w = motion_command.object_quat_w
    obj_ref_pos_b = local_pos_from_root_yaw(root_pos_w, root_quat_w, obj_ref_pos_w)
    obj_ref_quat_b = local_quat_from_root_yaw(root_quat_w, obj_ref_quat_w)
    obj_ref_rot6d_b = quat_to_rot6d_xyzw(obj_ref_quat_b)
    obj_delta_pos_b = obj_ref_pos_b - obj_pos_b
    obj_delta_quat = quat_mul(quat_inverse(obj_quat_b, w_last=True), obj_ref_quat_b, w_last=True)
    obj_delta_rot6d = quat_to_rot6d_xyzw(obj_delta_quat)

    ref_anchor_pos_b = local_pos_from_root_yaw(root_pos_w, root_quat_w, motion_command.ref_pos_w)
    ref_anchor_quat_b = local_quat_from_root_yaw(root_quat_w, motion_command.ref_quat_w)
    ref_anchor_rot6d_b = quat_to_rot6d_xyzw(ref_anchor_quat_b)
    ref_anchor_lin_vel_b = quat_rotate_inverse(yaw_quat(root_quat_w, w_last=True), motion_command.ref_lin_vel_w, w_last=True)
    ref_anchor_ang_vel_b = quat_rotate_inverse(yaw_quat(root_quat_w, w_last=True), motion_command.ref_ang_vel_w, w_last=True)

    obj_ref_18d = torch.cat(
        [
            obj_ref_pos_b,
            obj_ref_rot6d_b,
            obj_delta_pos_b,
            obj_delta_rot6d,
        ],
        dim=-1,
    )
    state_hist_frame = torch.cat(
        [
            base_lin_vel_b,
            base_ang_vel_b,
            projected_gravity_b,
            env.simulator.dof_pos,
            env.simulator.dof_vel,
            prev_action,
        ],
        dim=-1,
    )
    robot_ref_frame = torch.cat(
        [
            ref_anchor_pos_b,
            ref_anchor_rot6d_b,
            motion_command.joint_pos,
            ref_anchor_lin_vel_b,
            ref_anchor_ang_vel_b,
            motion_command.joint_vel,
        ],
        dim=-1,
    )
    actor_obs = torch.cat([obs_dict[key] for key in actor_obs_keys], dim=1)
    dist_xy, dist_xyz = distance_to_target(env)

    return {
        "actor_obs": actor_obs.detach().cpu().numpy(),
        "actions": actions.detach().cpu().numpy(),
        "prev_action": prev_action.detach().cpu().numpy(),
        "robot_root_state": root_state.detach().cpu().numpy(),
        "raw_robot_root_state": root_state.detach().cpu().numpy(),
        "base_lin_vel_b": base_lin_vel_b.detach().cpu().numpy(),
        "base_ang_vel_b": base_ang_vel_b.detach().cpu().numpy(),
        "projected_gravity_b": projected_gravity_b.detach().cpu().numpy(),
        "state_hist_frame": state_hist_frame.detach().cpu().numpy(),
        "dof_pos": env.simulator.dof_pos.detach().cpu().numpy(),
        "dof_vel": env.simulator.dof_vel.detach().cpu().numpy(),
        "robot_anchor_pose": torch.cat(
            [motion_command.robot_ref_pos_w, motion_command.robot_ref_quat_w], dim=-1
        ).detach().cpu().numpy(),
        "robot_anchor_velocity": torch.cat(
            [motion_command.robot_ref_lin_vel_w, motion_command.robot_ref_ang_vel_w], dim=-1
        ).detach().cpu().numpy(),
        "robot_ref_joint_pos": motion_command.joint_pos.detach().cpu().numpy(),
        "robot_ref_joint_vel": motion_command.joint_vel.detach().cpu().numpy(),
        "robot_ref_body_pos": motion_command.body_pos_relative_w.detach().cpu().numpy(),
        "robot_ref_body_quat": motion_command.body_quat_relative_w.detach().cpu().numpy(),
        "robot_ref_frame": robot_ref_frame.detach().cpu().numpy(),
        "obj_state": torch.cat([obj_pos_b, obj_quat_b], dim=-1).detach().cpu().numpy(),
        "raw_obj_state": torch.cat([obj_pos_w, obj_quat_w], dim=-1).detach().cpu().numpy(),
        "obj_velocity": torch.cat(
            [motion_command.simulator_object_lin_vel_w, motion_command.simulator_object_ang_vel_w], dim=-1
        ).detach().cpu().numpy(),
        "raw_obj_ref_state": torch.cat([obj_ref_pos_w, obj_ref_quat_w], dim=-1).detach().cpu().numpy(),
        "raw_obj_ref_velocity": torch.cat(
            [motion_command.object_lin_vel_w, motion_command.object_ang_vel_w], dim=-1
        ).detach().cpu().numpy(),
        "obj_ref_18d": obj_ref_18d.detach().cpu().numpy(),
        "obj_target_pos": target_pos_w.detach().cpu().numpy(),
        "motion_id": motion_command.motion_ids.detach().cpu().numpy().astype(np.int64),
        "motion_timestep": motion_command.time_steps.detach().cpu().numpy().astype(np.int64),
        "distance_to_target_xy": dist_xy.detach().cpu().numpy(),
        "distance_to_target_xyz": dist_xyz.detach().cpu().numpy(),
    }


def append_env_snapshot(buffers: list[list[dict[str, np.ndarray]]], snapshot: dict[str, np.ndarray]) -> None:
    num_envs = snapshot["actions"].shape[0]
    for env_id in range(num_envs):
        buffers[env_id].append({key: value[env_id].copy() for key, value in snapshot.items()})


def stack_episode(buffer: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = buffer[0].keys()
    return {key: np.stack([step[key] for step in buffer], axis=0) for key in keys}


def reset_envs(env: Any, env_ids: list[int]) -> dict[str, torch.Tensor]:
    if not env_ids:
        return env.obs_buf_dict
    ids = torch.tensor(env_ids, device=env.device, dtype=torch.long)
    env.reset_envs_idx(ids)
    refresh_ids = env._ensure_long_tensor(env._get_envs_to_refresh())
    if refresh_ids.numel() > 0:
        env._refresh_envs_after_reset(refresh_ids)
    env._compute_observations()
    env._clip_observations()
    return env.obs_buf_dict


def write_episode(
    output_dir: Path,
    episode_index: int,
    episode: dict[str, np.ndarray],
    args: argparse.Namespace,
    manifest_file: Any,
) -> None:
    episodes_dir = output_dir / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)
    path = episodes_dir / f"episode_{episode_index:06d}.npz"
    start_obj = episode["raw_obj_state"][0, :3]
    end_obj = episode["raw_obj_state"][-1, :3]
    target = episode["obj_target_pos"][-1]
    metadata = {
        "episode_index": episode_index,
        "task_description": args.task_description,
        "policy_kind": args.policy_kind,
        "success": True,
        "success_radius": args.success_radius,
        "success_axis": args.success_axis,
        "success_hold_steps": args.success_hold_steps,
        "success_min_displacement": args.success_min_displacement,
        "success_min_progress": args.success_min_progress,
        "num_steps": int(episode["actions"].shape[0]),
        "sample_rate_hz": args.sample_rate_hz,
        "dt": args.dt,
        "motion_id": int(episode["motion_id"][0]),
        "start_motion_timestep": int(episode["motion_timestep"][0]),
        "end_motion_timestep": int(episode["motion_timestep"][-1]),
        "object_start_xyz": start_obj.tolist(),
        "object_end_xyz": end_obj.tolist(),
        "object_target_xyz": target.tolist(),
        "final_distance_xy": float(episode["distance_to_target_xy"][-1]),
        "final_distance_xyz": float(episode["distance_to_target_xyz"][-1]),
    }
    np.savez_compressed(path, **episode, metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)))
    manifest_file.write(json.dumps({"path": str(path), **metadata}, ensure_ascii=False) + "\n")
    manifest_file.flush()


def write_dataset_metadata(output_dir: Path, args: argparse.Namespace, cfg: ExperimentConfig, motion_count: int) -> None:
    sim_fps = cfg.simulator.config.sim.fps
    control_decimation = cfg.simulator.config.sim.control_decimation
    sample_rate_hz = float(sim_fps) / float(control_decimation)
    metadata = {
        "checkpoint": args.checkpoint,
        "policy_kind": args.policy_kind,
        "motion_dir": args.motion_dir,
        "motion_glob": args.motion_glob,
        "motion_count": motion_count,
        "sim_fps": sim_fps,
        "control_decimation": control_decimation,
        "sample_rate_hz": sample_rate_hz,
        "dt": 1.0 / sample_rate_hz,
        "target_episodes": args.target_episodes,
        "num_envs": args.num_envs,
        "task_description": args.task_description,
        "success_condition": {
            "axis": args.success_axis,
            "radius_m": args.success_radius,
            "hold_steps": args.success_hold_steps,
            "min_episode_steps": args.min_episode_steps,
            "min_displacement_m": args.success_min_displacement,
            "min_progress_m": args.success_min_progress,
            "require_box_placed": args.require_box_placed,
            "box_placed_height_m": args.box_placed_height,
            "box_placed_speed_mps": args.box_placed_speed,
            "require_robot_standing": args.require_robot_standing,
            "stand_pelvis_height_m": args.stand_pelvis_height,
            "stand_base_speed_mps": args.stand_base_speed,
            "complete_hold_steps": args.complete_hold_steps,
        },
        "domain_randomization": {
            "noise_scale": args.noise_scale,
            "dof_pos_noise": args.dof_pos_noise,
            "root_pos_noise": args.root_pos_noise,
            "root_rot_noise": args.root_rot_noise,
            "root_lin_vel_noise": args.root_lin_vel_noise,
            "root_ang_vel_noise": args.root_ang_vel_noise,
            "object_pos_noise": args.object_pos_noise,
            "eval_start_timestep_range": args.eval_start_timestep_range,
            "randomize_target": args.randomize_target,
            "target_margin": args.target_margin,
            "target_jitter": args.target_jitter,
        },
        "format_version": 1,
        "diffusion_contract": {
            "tau": "Build windows from robot_root_state/raw_robot_root_state + dof_pos + dof_vel + actions.",
            "robot_ref": "Build windows from raw robot reference fields, or use robot_ref_frame as frame-local debug feature.",
            "obj_ref": "obj_ref_18d follows [obj_ref_pos_b3, obj_ref_rot_b_6d6, obj_delta_pos_b3, obj_delta_rot_6d6]. For exact horizon transforms, rebuild from raw_obj_ref_state at the window start frame.",
            "state_hist": "state_hist_frame follows [base_lin_vel_b3, base_ang_vel_b3, projected_gravity_b3, q, qd, prev_action].",
            "obj_state": "obj_state follows [current_obj_pos_b3, current_obj_quat_b_xyzw4]; raw_obj_state keeps world-frame xyz+quat.",
        },
    }
    del cfg
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")


def collect(args: argparse.Namespace) -> None:
    checkpoint_cfg = CheckpointConfig(checkpoint=args.checkpoint)
    saved_cfg, _ = load_saved_experiment_config(checkpoint_cfg)
    cfg = configure_eval(saved_cfg, args)
    sample_rate_hz = float(cfg.simulator.config.sim.fps) / float(cfg.simulator.config.sim.control_decimation)
    args.sample_rate_hz = sample_rate_hz
    args.dt = 1.0 / sample_rate_hz
    if abs(sample_rate_hz - 50.0) > 1e-6:
        raise ValueError(
            f"Collector expects 50Hz policy samples, but config gives {sample_rate_hz}Hz "
            f"(sim_fps={cfg.simulator.config.sim.fps}, "
            f"control_decimation={cfg.simulator.config.sim.control_decimation})."
        )

    motion_count = len(sorted(Path(args.motion_dir).glob(args.motion_glob)))
    if motion_count == 0:
        raise FileNotFoundError(f"No motion files found in {args.motion_dir} with glob {args.motion_glob}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"{manifest_path} exists. Pass --overwrite or use a new --output-dir.")

    if args.overwrite:
        # Clear stale episode files so a shorter new run cannot leave old episodes
        # (with higher indices) mixed in with the fresh ones.
        episodes_dir = output_dir / "episodes"
        if episodes_dir.exists():
            removed = 0
            for old in episodes_dir.glob("episode_*.npz"):
                old.unlink()
                removed += 1
            if removed:
                logger.info("Overwrite: removed {} stale episode files from {}", removed, episodes_dir)

    write_dataset_metadata(output_dir, args, cfg, motion_count)

    env, device, simulation_app = setup_simulation_environment(cfg)
    try:
        algo = setup_algo(cfg, args.checkpoint, env, device)
        policy = algo.get_inference_policy()
        obs_dict = env.reset_all()
        refresh_collector_targets(env, args)
        init_success_baselines(env, args)
        buffers: list[list[dict[str, np.ndarray]]] = [[] for _ in range(env.num_envs)]
        hold_counts = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        complete_counts = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        collected = 0

        with manifest_path.open("w", encoding="utf-8") as manifest_file, torch.inference_mode():
            for step in range(args.max_total_steps):
                dist_xy, dist_xyz = distance_to_target(env)
                dist = dist_xy if args.success_axis == "xy" else dist_xyz
                hold_counts = torch.where(dist <= args.success_radius, hold_counts + 1, torch.zeros_like(hold_counts))
                displacement, progress = success_motion_metrics(env, args, dist)

                # Completion = box placed near target + at rest + robot standing, held
                # for complete_hold_steps. This records the full put-down + stand-up
                # motion instead of stopping the moment the box passes over the target.
                completion_now = (dist <= args.success_radius) & task_completion_mask(env, args)
                complete_counts = torch.where(completion_now, complete_counts + 1, torch.zeros_like(complete_counts))

                success_ids = [
                    env_id
                    for env_id in range(env.num_envs)
                    if complete_counts[env_id].item() >= args.complete_hold_steps
                    and len(buffers[env_id]) >= args.min_episode_steps
                    and displacement[env_id].item() >= args.success_min_displacement
                    and progress[env_id].item() >= args.success_min_progress
                ]
                if success_ids:
                    for env_id in success_ids:
                        episode = stack_episode(buffers[env_id])
                        write_episode(output_dir, collected, episode, args, manifest_file)
                        collected += 1
                        buffers[env_id] = []
                        hold_counts[env_id] = 0
                        complete_counts[env_id] = 0
                        logger.info("Collected {}/{} successful episodes", collected, args.target_episodes)
                        if collected >= args.target_episodes:
                            return
                    obs_dict = reset_envs(env, success_ids)
                    success_tensor = torch.tensor(success_ids, device=env.device, dtype=torch.long)
                    refresh_collector_targets(env, args, success_tensor)
                    init_success_baselines(env, args, success_tensor)

                actor_obs = torch.cat([obs_dict[key] for key in algo.actor_obs_keys], dim=1)
                actions = policy({"actor_obs": actor_obs})
                snapshot = make_snapshot(env, obs_dict, actions, algo.actor_obs_keys)
                append_env_snapshot(buffers, snapshot)
                obs_dict, _, dones, _ = env.step({"actions": actions})

                done_ids = dones.nonzero(as_tuple=False).flatten().tolist()
                for env_id in done_ids:
                    if buffers[env_id]:
                        logger.debug("Discarding env {} episode after env termination.", env_id)
                    buffers[env_id] = []
                    hold_counts[env_id] = 0
                    complete_counts[env_id] = 0
                if done_ids:
                    done_tensor = torch.tensor(done_ids, device=env.device, dtype=torch.long)
                    refresh_collector_targets(env, args, done_tensor)
                    init_success_baselines(env, args, done_tensor)

                if step % 1000 == 0 and step > 0:
                    logger.info("Step {}: collected {}/{}", step, collected, args.target_episodes)

        logger.warning(
            "Stopped after max_total_steps={} with {}/{} episodes.",
            args.max_total_steps,
            collected,
            args.target_episodes,
        )
    except Exception:
        error_path = output_dir / "collector_error.log"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        logger.exception("Collector failed. Full traceback saved to {}", error_path)
        raise
    finally:
        close_simulation_app(simulation_app)


def main() -> None:
    args = build_parser().parse_args()
    collect(args)


if __name__ == "__main__":
    main()
