# InstinctLab H1

This repository is based on the original InstinctLab project:

- Original repository: https://github.com/project-instinct/InstinctLab

This codebase keeps the original InstinctLab foundation and adds my ongoing H1-related modifications, including:

- H1 45-DoF asset integration
- H1 flat locomotion task configuration
- H1 parkour task configuration and registration
- H1 SMPL-to-joint retargeting for parkour AMP motions
- H1 train and play task registration
- H1 visualization fixes for local URDF mesh loading

Development on this H1 branch will continue, and more H1-related changes will be added and pushed here over time.

## Attribution

The original framework, structure, and upstream code come from Project Instinct's InstinctLab repository. This repository is a modified derivative focused on H1 support.

## License

This repository remains subject to the original project license and any inherited upstream licensing terms. See [LICENSE](LICENSE).

## H1 Quick Start

Train H1 flat locomotion headless:

```bash
python scripts/instinct_rl/train.py \
    --headless \
    --task=Instinct-Locomotion-Flat-H1-v0 \
    --num_envs=1024 \
    --max_iterations=5000 \
    --experiment_name=locomotion_h1_3_22 \
    --run_name=flat_v0_video \
    --video --video_interval=2000 --video_length=300
```

Visualize H1 training:

```bash
python scripts/instinct_rl/train.py \
    --task=Instinct-Locomotion-Flat-H1-v0 \
    --num_envs=16 \
    --max_iterations=5000 \
    --experiment_name=locomotion_h1_3_22 \
    --run_name=flat_v0_video \
    --video --video_interval=2000 --video_length=300
```

Play a trained H1 checkpoint:

```bash
python scripts/instinct_rl/play.py \
    --task=Instinct-Locomotion-Flat-H1-Play-v0 \
    --num_envs=1 \
    --load_run=/path/to/h1_locomotion_flat/<run_dir> \
    --checkpoint=model_5000.pt
```

Train H1 parkour headless:

```bash
python scripts/instinct_rl/train.py \
    --headless \
    --task=Instinct-Parkour-Target-Amp-H1-v0 \
    --num_envs=1024 \
    --max_iterations=5000 \
    --experiment_name=parkour_h1_4_4 \
    --run_name=v0_baseline_video \
    --video --video_interval=2000 --video_length=300
```

Visualize H1 parkour training:

```bash
python scripts/instinct_rl/train.py \
    --task=Instinct-Parkour-Target-Amp-H1-v0 \
    --num_envs=1 \
    --max_iterations=500 \
    --experiment_name=parkour_h1_4_4 \
    --run_name=v0_baseline_video \
    --video --video_interval=2000 --video_length=300
```

## Notes

- The H1 visualization path uses a local-path URDF variant so mesh assets resolve correctly in Isaac Sim.
- H1 parkour support adds a dedicated `tasks/parkour/config/h1/` overlay, H1-specific motion-reference settings, and H1 camera prim-path fixes for Isaac Sim.
- The parkour terrain generator intentionally creates walled terrain cells; this is expected in visual runs and not a rendering bug.
- If you publish this repository, keep the attribution and license files intact.
