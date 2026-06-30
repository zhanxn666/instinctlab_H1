# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import csv
import multiprocessing as mp
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip


# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--logroot", type=str, default=None, help="Override default log root path, typically `log/instinct_rl/`."
)
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed",
    action="store_true",
    default=False,
    help="Enable distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument(
    "--local-rank",
    type=int,
    help="Local rank for distributed training. No need to add manually, it will be set automatically in the script.",
)
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
parser.add_argument(
    "--save_commands",
    action="store_true",
    default=False,
    help="Save the base_velocity command trace to a CSV file during training.",
)
parser.add_argument(
    "--command_log_name",
    type=str,
    default="base_velocity_commands.csv",
    help="Filename for the saved command trace under the run directory.",
)
parser.add_argument(
    "--verify-motion-ref",
    action="store_true",
    default=False,
    help="Verify AMP motion reference data on first step (prints joint pos to stdout, then exits).",
)
# train.py specific arguments
parser.add_argument("--cprofile", action="store_true", default=False, help="Enable cProfile.")
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if "LOCAL_RANK" in os.environ:
    args_cli.distributed = True

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch
import torch.distributed as dist
from datetime import datetime

from instinct_rl.runners import OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper
from instinctlab.utils.wrappers.instinct_rl import InstinctRlOnPolicyRunnerCfg

# wait for attach if in debug mode
if args_cli.debug:
    # import typing; typing.TYPE_CHECKING = True
    import debugpy

    ip_address = ("0.0.0.0", 6789)
    print("Process: " + " ".join(sys.argv[:]))
    print("Is waiting for attach at address: %s:%d" % ip_address, flush=True)
    debugpy.listen(ip_address)
    debugpy.wait_for_client()
    debugpy.breakpoint()

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


class CommandHistoryWrapper(gym.Wrapper):
    """Save a compact base-velocity command trace during training."""

    def __init__(self, env, log_dir: str, file_name: str = "base_velocity_commands.csv"):
        super().__init__(env)
        self._command_name = "base_velocity"
        self._step_idx = 0
        self._log_path = Path(log_dir) / "commands" / file_name
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log_path.open("w", newline="")
        self._writer = csv.DictWriter(
            self._log_file,
            fieldnames=[
                "step",
                "sim_time_s",
                "env0_lin_vel_x",
                "env0_lin_vel_y",
                "env0_ang_vel_z",
                "mean_lin_vel_x",
                "mean_lin_vel_y",
                "mean_ang_vel_z",
                "mean_lin_vel_xy_norm",
                "standing_ratio",
            ],
        )
        self._writer.writeheader()
        print(f"[INFO] Saving command trace to: {self._log_path}")

    def _get_command_snapshot(self):
        command = self.unwrapped.command_manager.get_command(self._command_name).detach().cpu()
        if command.ndim == 1:
            command = command.unsqueeze(0)
        env0 = command[0]
        mean_command = command.mean(dim=0)
        mean_lin_speed = torch.norm(command[:, :2], dim=1).mean()
        standing_ratio = (
            (torch.norm(command[:, :2], dim=1) < 1e-6) & (torch.abs(command[:, 2]) < 1e-6)
        ).float().mean()
        return {
            "env0_lin_vel_x": env0[0].item(),
            "env0_lin_vel_y": env0[1].item(),
            "env0_ang_vel_z": env0[2].item(),
            "mean_lin_vel_x": mean_command[0].item(),
            "mean_lin_vel_y": mean_command[1].item(),
            "mean_ang_vel_z": mean_command[2].item(),
            "mean_lin_vel_xy_norm": mean_lin_speed.item(),
            "standing_ratio": standing_ratio.item(),
        }

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        command_log = self._get_command_snapshot()
        command_log["step"] = self._step_idx
        command_log["sim_time_s"] = self._step_idx * self.unwrapped.step_dt
        self._writer.writerow(command_log)
        self._log_file.flush()
        self._step_idx += 1
        return obs, reward, terminated, truncated, info

    def close(self):
        try:
            if hasattr(self, "_log_file") and not self._log_file.closed:
                self._log_file.flush()
                self._log_file.close()
        finally:
            return super().close()


class MotionRefVerifyWrapper(gym.Wrapper):
    """One-shot verification: print AMP motion reference joint positions on first step."""

    def __init__(self, env):
        super().__init__(env)
        self._checked = False

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if not self._checked:
            self._checked = True
            self._verify_motion_ref()
        return obs, reward, terminated, truncated, info

    def _verify_motion_ref(self):
        print("\n" + "=" * 70)
        print("[MotionRefVerify] Checking AMP motion reference data ...")
        print("=" * 70)
        try:
            mr = self.unwrapped.scene.motion_reference
            ref = mr.get_init_reference_state(torch.arange(
                min(8, self.unwrapped.num_envs), device=self.unwrapped.device
            ))
            jp = ref.joint_pos  # (num_envs, num_dofs)
            jv = ref.joint_vel

            print(f"  joint_pos shape: {jp.shape}")
            print(f"  joint_vel shape: {jv.shape}")
            print(f"  NaN in joint_pos:  {torch.isnan(jp).any().item()}")
            print(f"  Inf in joint_pos:  {torch.isinf(jp).any().item()}")
            print(f"  AllZero joint_pos: {(jp.abs().sum(-1) < 1e-6).float().mean().item():.4f}")
            print(f"  NaN in joint_vel:  {torch.isnan(jv).any().item()}")

            # Per-env: fraction of DOFs with non-zero values
            nz_per_env = (jp.abs() > 1e-6).float().mean(dim=-1)
            print(f"  Non-zero DOF ratio per env (first 8):")
            for i in range(min(8, jp.shape[0])):
                flag = "⚠️ ZERO!" if nz_per_env[i] < 0.1 else "✓"
                print(f"    env {i}: {nz_per_env[i].item():.4f}  {flag}")

            # Check locomotion joints specifically
            if hasattr(mr, 'isaac_joint_names'):
                names = mr.isaac_joint_names
                loco_kw = ['hip', 'knee', 'ankle', 'torso']
                print(f"\n  Locomotion joints (first 3 envs):")
                for i in range(min(3, jp.shape[0])):
                    print(f"    env {i}:")
                    for j, name in enumerate(names):
                        if any(k in name for k in loco_kw):
                            val = jp[i, j].item()
                            flag = "" if abs(val) > 1e-4 else " ⚠️ ZERO"
                            print(f"      {name:<30s} = {val:+.6f}{flag}")

            if nz_per_env.mean() > 0.1:
                print("\n  ✅ Motion reference data is NON-ZERO — AMP pipeline is working.")
            else:
                print("\n  ❌ Motion reference data is ALL ZEROS — AMP pipeline is broken!")
        except Exception as e:
            print(f"\n  ❌ Error accessing motion reference: {e}")
        print("=" * 70 + "\n")


# set affinity of in multiprocessing
def auto_affinity():
    rank = int(os.environ["RANK"])  # Get rank assigned by torch
    num_cores = mp.cpu_count() // torch.cuda.device_count()
    core_range = range(rank * num_cores, (rank + 1) * num_cores)
    core_mask = ",".join(map(str, core_range))
    os.system(f"taskset -cp {core_mask} {os.getpid()}")
    print("Affinity auto updated to:", core_mask, "for rank:", rank)


@hydra_task_config(args_cli.task, "instinct_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: InstinctRlOnPolicyRunnerCfg):
    """Train with Instinct-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_instinct_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # prepare configs for distributed training
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(
            backend="nccl",
            rank=app_launcher.local_rank,
            world_size=int(os.getenv("WORLD_SIZE", 1)),
        )
        auto_affinity()
        local_rank, world_size = dist.get_rank(), dist.get_world_size()
        env_cfg.seed += local_rank
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"
        print(
            f"[INFO] Distributed training with rank: {local_rank}, world size: {world_size}, rank: {os.environ['RANK']}"
        )

    # specify directory for logging experiments
    if args_cli.logroot is None:
        log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
        log_root_path = os.path.abspath(log_root_path)
    else:
        log_root_path = args_cli.logroot

    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y%m%d_%H%M%S")
    if getattr(env_cfg, "run_name", None):
        log_dir += f"_{env_cfg.run_name}"
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
        for h_args in hydra_args:
            log_dir += "_"
            log_dir += h_args.split("=")[0].split(".")[-1]
            log_dir += "-"
            log_dir += h_args.split("=")[1]
    log_dir = os.path.join(log_root_path, log_dir)

    if agent_cfg.resume:
        if os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(os.path.dirname(agent_cfg.load_run), os.path.basename(agent_cfg.load_run), agent_cfg.load_checkpoint)  # type: ignore
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        print(f"[INFO] Resuming experiment from directory: {resume_path}")
        resume_run_name = os.path.basename(os.path.dirname(resume_path))
        log_dir += f"_from{resume_run_name.split('_')[0]}_{resume_run_name.split('_')[1]}"

    # Initialize WandB when requested. This will sync TensorBoard logs to WandB via
    # `sync_tensorboard=True`. Only initialize on rank 0 in distributed runs.
    if getattr(agent_cfg, "logger", None) == "wandb":
        try:
            import wandb
        except Exception:
            wandb = None
            print("[WARN] WandB requested but not installed. Install `wandb` to enable logging.")

        if wandb is not None:
            is_rank0 = (not dist.is_initialized()) or (dist.get_rank() == 0)
            if is_rank0:
                wandb_init_kwargs = {
                    "project": agent_cfg.wandb_project if getattr(agent_cfg, "wandb_project", None) else agent_cfg.experiment_name,
                    "name": os.path.basename(log_dir),
                    "dir": log_dir,
                    "sync_tensorboard": True,
                }
                if getattr(agent_cfg, "wandb_entity", None):
                    wandb_init_kwargs["entity"] = agent_cfg.wandb_entity
                try:
                    wandb.init(**wandb_init_kwargs)
                    print(f"[INFO] WandB initialized: {wandb_init_kwargs}")
                except Exception as e:
                    print(f"[WARN] WandB init failed: {e}")
            else:
                print("[INFO] WandB not initialized on non-zero rank process.")

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    if args_cli.save_commands:
        env = CommandHistoryWrapper(env, log_dir=log_dir, file_name=args_cli.command_log_name)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    # create runner from instinct-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    if not ("LOCAL_RANK" in os.environ and dist.get_rank() > 0):
        # prevent dumping the config in non-rank-0 process
        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    if args_cli.cprofile:
        import cProfile

        cprofile = cProfile.Profile()
        print(
            "Profiling enabled, a .profile file will be saved in the log directory after the program successfully"
            " finished."
        )
        cprofile.enable()

    # run training
    runner.learn(
        num_learning_iterations=agent_cfg.max_iterations,
        init_at_random_ep_len=getattr(agent_cfg, "init_at_random_ep_len", False),
    )

    if args_cli.cprofile:
        cprofile.disable()
        cprofile.dump_stats(os.path.join(log_dir, "cprofile_stats.profile"))

    if "LOCAL_RANK" in os.environ:
        dist.destroy_process_group()
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
