# InstinctLab H1

This repository is based on the original InstinctLab project:

- Original repository: https://github.com/project-instinct/InstinctLab

This codebase keeps the original InstinctLab foundation and adds my ongoing H1-related modifications, including:

- H1 45-DoF asset integration
- H1 flat locomotion task configuration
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

## Notes

- The H1 visualization path uses a local-path URDF variant so mesh assets resolve correctly in Isaac Sim.
- If you publish this repository, keep the attribution and license files intact.
