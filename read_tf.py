import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

log_dir = '/home/e706/zhanxiangning/humanoid/InstinctLab/logs/instinct_rl/h1_parkour/20260503_212649_h1_smooth_walk_only_nohand_learning_rate-3e-4'
ea = EventAccumulator(log_dir)
ea.Reload()
tags = ea.Tags()['scalars']

print([t for t in tags if t.startswith('Train/')])
