# Parkour Task

## Basic Usage Guidelines

### Parkour Task

**Task IDs:**

- `Instinct-Parkour-Target-Amp-G1-v0`
- `Instinct-Parkour-Target-Amp-H1-v0`

1. Go to the robot-specific config and set the `path` and `filtered_motion_selection_filepath` in `AmassMotionCfg` to the reference motion you want to use.

- G1: `config/g1/g1_parkour_target_amp_cfg.py`
- H1: `config/h1/h1_parkour_target_amp_cfg.py`

2. Train the policy.

G1:
```bash
python scripts/instinct_rl/train.py --headless --task=Instinct-Parkour-Target-Amp-G1-v0
```

H1:
```bash
python scripts/instinct_rl/train.py --headless --task=Instinct-Parkour-Target-Amp-H1-v0
```

3. Play trained policy (load_run must be provided, absolute path is recommended, or use `--no_resume` to visualize untrained policy):

G1:
```bash
python source/instinctlab/instinctlab/tasks/parkour/scripts/play.py --task=Instinct-Parkour-Target-Amp-G1-v0 --load_run=<run_name>
```

H1:
```bash
python scripts/instinct_rl/play.py --task=Instinct-Parkour-Target-Amp-H1-Play-v0 --load_run=<run_name>
```

4. Export trained policy (load_run must be provided, absolute path is recommended):

```bash
python source/instinctlab/instinctlab/tasks/parkour/scripts/play.py --task=Instinct-Parkour-Target-Amp-G1-v0 --load_run=<run_name> --exportonnx --useonnx
```

## H1 Notes

- H1 parkour is configured in `config/h1/` and uses the H1 45-DoF asset plus an H1-specific SMPL retarget function.
- The H1 motion-reference root is attached to `Robot/pelvis` rather than the G1 `torso_link` path.
- The H1 camera prim is attached under `Robot/torso_link/d435_rgb_module_link` to match the imported USD hierarchy.
- The default parkour terrain intentionally contains walled sub-terrains. For easier visual debugging, use the play variant or reduce the number of environments.

## Common Options

- `--num_envs`: Number of parallel environments (default varies by task)
- `--keyboard_control`: Enable keyboard control during playing
- `--load_run`: Run name to load checkpoint from for playing
- `--video`: Record training/playback videos
- `--exportonnx`: Export the trained model to ONNX format for onboard deployment during playing
- `--useonnx`: Use the ONNX model for inference during playing (requires `--exportonnx`)
