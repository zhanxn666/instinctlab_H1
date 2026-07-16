"""Script to play a checkpoint if an RL agent from Instinct-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import subprocess
import sys

import imageio.v2 as imageio

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RL agent with Instinct-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=3000, help="Length of the recorded video (in steps).")
parser.add_argument("--video_start_step", type=int, default=0, help="Start step for the simulation.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--exportonnx", action="store_true", default=False, help="Export policy as ONNX model.")
parser.add_argument("--debug_log", action="store_true", default=False, help="Log debug CSV for sim2sim comparison.")
parser.add_argument("--debug", action="store_true", default=False, help="Enable debug mode.")
parser.add_argument("--no_resume", default=None, action="store_true", help="Force play in no resume mode.")
# custom play arguments
parser.add_argument("--env_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--agent_cfg", action="store_true", default=False, help="Load configuration from file.")
parser.add_argument("--sample", action="store_true", default=False, help="Sample actions instead of using the policy.")
parser.add_argument("--zero_act_until", type=int, default=0, help="Zero actions until this timestep.")
parser.add_argument(
    "--no_terminate", action="store_true", default=False, help="Do not remove termination conditions in simulation."
)
parser.add_argument(
    "--aux_reward",
    action="store_true",
    default=False,
    help="Whether to assign auxiliary rewards to each of the env's reward term.",
)
# append Instinct-RL cli arguments
cli_args.add_instinct_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import numpy as np
import os
import time
import torch
import csv
from datetime import datetime

from instinct_rl.runners import OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import load_yaml
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# Import extensions to set up environment tasks
import instinctlab.tasks  # noqa: F401
from instinctlab.managers.reward_manager import MultiRewardManager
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


def main():
    """Play with Instinct-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: InstinctRlOnPolicyRunnerCfg = cli_args.parse_instinct_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "instinct_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    agent_cfg.load_run = args_cli.load_run
    if agent_cfg.load_run is not None:
        print(f"[INFO] Loading experiment from directory: {log_root_path}")
        if os.path.isabs(agent_cfg.load_run):
            resume_path = get_checkpoint_path(
                os.path.dirname(agent_cfg.load_run), os.path.basename(agent_cfg.load_run), agent_cfg.load_checkpoint
            )
        else:
            resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
        log_dir = os.path.dirname(resume_path)
    elif not args_cli.no_resume:
        raise RuntimeError(
            f"\033[91m[ERROR] No checkpoint specified and play.py resumes from a checkpoint by default. Please specify"
            f" a checkpoint to resume from using --load_run or use --no_resume to disable this behavior.\033[0m"
        )
    else:
        print(f"[INFO] No experiment directory specified. Using default: {log_root_path}")
        log_dir = os.path.join(log_root_path, agent_cfg.run_name + "_play")
        resume_path = "model_scratch.pt"

    if args_cli.env_cfg:
        env_cfg = load_yaml(os.path.join(log_dir, "params", "env.yaml"))
    if args_cli.agent_cfg:
        agent_cfg_dict = load_yaml(os.path.join(log_dir, "params", "agent.yaml"))
    else:
        agent_cfg_dict = agent_cfg.to_dict()

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == args_cli.video_start_step,
            "video_length": args_cli.video_length,
            "disable_logger": True,
            "name_prefix": f"model_{resume_path.split('_')[-1].split('.')[0]}",
        }
        print("[INFO] Recording videos during playing.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # react to custom play arguments
    if args_cli.no_terminate:
        # NOTE: This is only applicable with shadowing task
        env.unwrapped.termination_manager._term_cfgs = [
            env.unwrapped.termination_manager._term_cfgs[
                env.unwrapped.termination_manager._term_names.index("dataset_exhausted")
            ]
        ]
        env.unwrapped.termination_manager._term_names = ["dataset_exhausted"]

    # wrap around environment for instinct-rl
    env = InstinctRlVecEnvWrapper(env)

    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg_dict, log_dir=None, device=agent_cfg.device)
    if agent_cfg.load_run is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    if args_cli.sample:
        policy = ppo_runner.alg.actor_critic.act
    else:
        policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    if agent_cfg.load_run is not None:
        export_model_dir = os.path.join(log_dir, "exported")
        if args_cli.exportonnx:
            assert env.unwrapped.num_envs == 1, "Exporting to ONNX is only supported for single environment."
            if not os.path.exists(export_model_dir):
                os.makedirs(export_model_dir)
            obs, _ = env.get_observations()
            ppo_runner.export_as_onnx(obs, export_model_dir)

    # reset environment
    obs, _ = env.get_observations()
    timestep = 0
    rgb_video_frames = []

    # --- CSV debug logging (for sim2sim comparison) ---
    csv_file = None
    csv_writer = None
    J = [7, 8, 11, 12, 15, 16, 0, 1, 2, 3, 4]  # policy indices
    if args_cli.debug_log:
        debug_log_dir = os.path.join(log_dir, "debug_logs")
        os.makedirs(debug_log_dir, exist_ok=True)
        csv_path = os.path.join(debug_log_dir, f"play_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "step", "time",
            "cmd_x", "cmd_y", "cmd_yaw",
            "grav_x", "grav_y", "grav_z",
            "base_ang_vel_x", "base_ang_vel_y", "base_ang_vel_z",
            "act_hip_pitch_L", "act_hip_pitch_R", "act_knee_L", "act_knee_R",
            "act_ankle_L", "act_ankle_R",
            "act_yaw_L", "act_yaw_R", "act_torso",
            "act_hip_roll_L", "act_hip_roll_R",
            "jpos_knee_L", "jpos_knee_R", "jpos_ankle_L", "jpos_ankle_R",
            "jpos_hip_pitch_L", "jpos_hip_pitch_R",
        ])
        print(f"[PLAY-DEBUG] Logging to: {csv_path}")
    t0 = time.time()

    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            if timestep < args_cli.zero_act_until:
                actions[:] = 0.0
            # env stepping
            obs, rewards, dones, infos = env.step(actions)
            if timestep % 10 == 0: print(f"Timestep {timestep}: Max action range: {actions.abs().max().item():.3f}, Mean commands: {env.unwrapped.command_manager.get_command('base_velocity').abs().mean().item():.3f}")

            # --- CSV log write (every step) ---
            if args_cli.debug_log:
                try:
                    robot = env.unwrapped.scene["robot"]
                    root_ang_vel = robot.data.root_ang_vel_b[0].cpu().numpy()
                    projected_gravity = robot.data.projected_gravity_b[0].cpu().numpy()
                    joint_pos = robot.data.joint_pos[0].cpu().numpy()
                    cmd = env.unwrapped.command_manager.get_command("base_velocity")[0].cpu().numpy()
                    act = actions[0].cpu().numpy()
                    csv_writer.writerow([
                        timestep, round(time.time() - t0, 4),
                        round(float(cmd[0]), 4), round(float(cmd[1]), 4), round(float(cmd[2]), 4),
                        round(float(projected_gravity[0]), 4), round(float(projected_gravity[1]), 4), round(float(projected_gravity[2]), 4),
                        round(float(root_ang_vel[0]), 4), round(float(root_ang_vel[1]), 4), round(float(root_ang_vel[2]), 4),
                        round(float(act[J[0]]), 4), round(float(act[J[1]]), 4),
                        round(float(act[J[2]]), 4), round(float(act[J[3]]), 4),
                        round(float(act[J[4]]), 4), round(float(act[J[5]]), 4),
                        round(float(act[J[6]]), 4), round(float(act[J[7]]), 4),
                        round(float(act[J[8]]), 4), round(float(act[J[9]]), 4),
                        round(float(act[J[10]]), 4),
                        round(float(joint_pos[J[2]]), 4), round(float(joint_pos[J[3]]), 4),
                        round(float(joint_pos[J[4]]), 4), round(float(joint_pos[J[5]]), 4),
                        round(float(joint_pos[J[0]]), 4), round(float(joint_pos[J[1]]), 4),
                    ])
                except Exception as e:
                    if timestep <= 1:
                        print(f"[PLAY-DEBUG] CSV write error (step {timestep}): {e}")
            if args_cli.video and timestep >= args_cli.video_start_step and hasattr(env.unwrapped.scene, "rgb_camera"):
                rgb_frame = env.unwrapped.scene["rgb_camera"].data.output["rgb"][0].detach().cpu().numpy()
                if rgb_frame.dtype != np.uint8:
                    rgb_frame = np.clip(rgb_frame, 0.0, 255.0).astype(np.uint8)
                rgb_video_frames.append(rgb_frame)
        timestep += 1

        # override reward terms if auxiliary reward is enabled
        if args_cli.aux_reward:
            # NOTE: This is only applicable when reward_term has `.reward` to be overridden
            aux_rewards = ppo_runner.alg.compute_auxiliary_reward(infos["observations"])
            for aux_reward_name, aux_reward in aux_rewards.items():
                aux_term_cfg = env.unwrapped.reward_manager.get_term_cfg(aux_reward_name)  # type: ignore
                aux_term_cfg.func.reward[:] = aux_reward * getattr(ppo_runner.alg, aux_reward_name + "_coef", 1.0)

        # exit the loop if video_length is meet
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

    # close the simulator
    env.close()
    if args_cli.debug_log:
        csv_file.close()
        print(f"[PLAY-DEBUG] CSV saved: {csv_path}")

    if args_cli.video:
        if rgb_video_frames:
            rgb_video_path = os.path.join(
                log_dir,
                "videos",
                "play",
                f"model_{resume_path.split('_')[-1].split('.')[0]}-rgb_mount.mp4",
            )
            os.makedirs(os.path.dirname(rgb_video_path), exist_ok=True)
            imageio.mimwrite(rgb_video_path, rgb_video_frames, fps=50)
            print(f"[INFO] Saved mounted RGB camera video to: {rgb_video_path}")
        subprocess.run(
            [
                "code",
                "-r",
                os.path.join(log_dir, "videos", "play", f"model_{resume_path.split('_')[-1].split('.')[0]}-step-0.mp4"),
            ]
        )


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
