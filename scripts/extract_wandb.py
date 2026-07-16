#!/usr/bin/env python3
"""Extract training history from local .wandb files and produce merged plots."""

import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

# Insert wandb path
sys.path.insert(0, '/home/zxn/.conda/envs/instinctlab/lib/python3.11/site-packages')
from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2


def extract_wandb_history(wandb_path):
    """Extract all history data from a .wandb file.
    
    Returns {global_step: {key: value}} using global_step as the x-axis (RL iterations).
    """
    ds = datastore.DataStore()
    ds.open_for_scan(wandb_path)

    step_items = defaultdict(dict)

    while True:
        data = ds.scan_data()
        if data is None:
            break
        try:
            rec = wandb_internal_pb2.Record()
            rec.ParseFromString(data)
            if rec.HasField('history'):
                gstep = None
                kv_pairs = []
                for item in rec.history.item:
                    nk = item.nested_key
                    if len(nk) == 0:
                        continue
                    key = nk[0]
                    val_str = item.value_json
                    try:
                        if val_str == 'NaN':
                            val = float('nan')
                        elif val_str == 'Infinity':
                            val = float('inf')
                        elif val_str == '-Infinity':
                            val = float('-inf')
                        else:
                            val = float(val_str)
                    except ValueError:
                        val = val_str
                    kv_pairs.append((key, val))
                    if key == 'global_step':
                        gstep = int(val)
                if gstep is not None:
                    for k, v in kv_pairs:
                        step_items[gstep][k] = v
        except Exception:
            pass
    return step_items


def merge_runs(run_dirs, base_path):
    """Merge multiple wandb runs with cumulative global_step offsets."""
    # First pass: determine offsets
    max_steps = []
    for label, dir_name in run_dirs:
        wandb_dir = os.path.join(base_path, dir_name, "wandb")
        for item in os.listdir(wandb_dir):
            if item.startswith("run-"):
                run_dir = os.path.join(wandb_dir, item)
                for f in os.listdir(run_dir):
                    if f.endswith(".wandb"):
                        wandb_file = os.path.join(run_dir, f)
                        step_items = extract_wandb_history(wandb_file)
                        gsteps = sorted(step_items.keys())
                        max_steps.append(gsteps[-1] if gsteps else 0)
                        break
                break
    
    # Compute offsets
    offsets = [0]
    for i in range(1, len(max_steps)):
        offsets.append(offsets[-1] + max_steps[i-1] + 1)
    
    # Second pass: collect all data with offset
    all_data = {}
    for idx, (label, dir_name) in enumerate(run_dirs):
        wandb_dir = os.path.join(base_path, dir_name, "wandb")
        for item in os.listdir(wandb_dir):
            if item.startswith("run-"):
                run_dir = os.path.join(wandb_dir, item)
                for f in os.listdir(run_dir):
                    if f.endswith(".wandb"):
                        wandb_file = os.path.join(run_dir, f)
                        print(f"Extracting: {label} (offset={offsets[idx]})...")
                        step_items = extract_wandb_history(wandb_file)
                        gsteps = sorted(step_items.keys())
                        print(f"  global_step range: {gsteps[0]} - {gsteps[-1]} ({len(gsteps)} unique)")
                        
                        for gstep in gsteps:
                            adjusted_step = gstep + offsets[idx]
                            for k, v in step_items[gstep].items():
                                if k not in all_data:
                                    all_data[k] = []
                                all_data[k].append((adjusted_step, v))
                        break
                break
    
    # Compute derived metrics: mean rewards = sum / timestep
    reward_keys = [k for k in all_data if '/sum' in k and k.startswith('Episode_Reward/')]
    for sum_key in reward_keys:
        timestep_key = sum_key.replace('/sum', '/timestep')
        mean_key = sum_key.replace('/sum', '/mean')
        if timestep_key in all_data:
            sum_dict = {s: v for s, v in all_data[sum_key]}
            ts_dict = {s: v for s, v in all_data[timestep_key]}
            common_steps = sorted(set(sum_dict.keys()) & set(ts_dict.keys()))
            all_data[mean_key] = [
                (s, sum_dict[s] / ts_dict[s] if ts_dict[s] > 0 else float('nan'))
                for s in common_steps
            ]
    
    return all_data


def plot_key_metrics(all_data, output_dir):
    """Plot key training metrics in a clean summary figure."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Define key metrics (actual wandb key, display label)
    key_metrics = [
        # Reward tracking
        ('Episode_Reward/rewards_track_lin_vel_xy_exp/mean', 'Lin Vel Tracking Reward\n(mean per timestep)'),
        ('Episode_Reward/rewards_track_ang_vel_z_exp/mean', 'Ang Vel Tracking Reward\n(mean per timestep)'),
        ('Episode_Reward/rewards_is_alive/mean', 'Is Alive Reward\n(mean per timestep)'),
        # Episode stats
        ('Train/mean_episode_length', 'Mean Episode Length\n(env steps)'),
        ('Train/mean_reward_0', 'Mean Total Reward\n(per episode)'),
        # Losses
        ('Loss/total_loss', 'PPO Total Loss'),
        ('Loss/value_loss', 'Value Loss'),
        ('Loss/surrogate_loss', 'Surrogate Loss (Policy)'),
        ('Loss/entropy', 'Policy Entropy'),
        # AMP
        ('Step/discriminator_reward', 'AMP Discriminator\nStyle Reward'),
        ('Loss/discriminator_loss', 'Discriminator Loss'),
        ('Loss/amp_total_loss', 'AMP Total Loss'),
        # Curriculum & Progress
        ('Episode/Curriculum/terrain_levels', 'Terrain Level\n(Curriculum)'),
        ('Episode_Monitor/parkour_progress_success_rate', 'Stair Success Rate'),
        ('Episode_Monitor/parkour_progress_upward_dist', 'Stair Upward Dist (m)'),
        ('Episode_Monitor/foothold_stat_foothold/ep_safe_ratio_mean', 'Foothold Safe Ratio'),
        # Training
        ('Loss/learning_rate', 'Learning Rate'),
        ('Train/grad_norm', 'Gradient Norm'),
        # Performance
        ('Perf/total_fps', 'Total FPS'),
    ]
    
    # Filter to available metrics
    available = [(k, label) for k, label in key_metrics if k in all_data]
    print(f"\nKey metrics available: {len(available)}/{len(key_metrics)}")
    
    n = len(available)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.2))
    axes = np.atleast_1d(axes).flatten()
    
    for i, (key, label) in enumerate(available):
        ax = axes[i]
        data_points = sorted(all_data[key], key=lambda x: x[0])
        
        xs, ys = [], []
        for s, v in data_points:
            if isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)):
                xs.append(s)
                ys.append(v)
        
        if len(xs) == 0:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(label, fontsize=9, fontweight='bold')
            continue
        
        if len(xs) > 3000:
            idx = np.linspace(0, len(xs) - 1, 3000, dtype=int)
            xs = [xs[j] for j in idx]
            ys = [ys[j] for j in idx]
        
        ax.plot(xs, ys, linewidth=0.7, color='#2196F3', alpha=0.85)
        ax.set_title(label, fontsize=8, fontweight='bold')
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25, linestyle='--')
        
        ymin, ymax = ax.get_ylim()
        
        if 'learning_rate' in key.lower():
            ax.set_yscale('log')
        
        max_x = max(xs) if xs else 0
        if max_x > 10000:
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}k'))
    
    for i in range(n, len(axes)):
        axes[i].set_visible(False)
    
    plt.suptitle('H1 Parkour Training Curves — Baseline v2 Official Motion\n(3 consecutive runs, merged global_step)',
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, 'training_curves_key.png')
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved key metrics plot: {output_path}")
    plt.close()
    
    # ---- All metrics grid ----
    return plot_all_metrics(all_data, output_dir)


def plot_all_metrics(all_data, output_dir):
    """Plot all metrics in a large grid."""
    exclude = {'_step', '_timestamp', '_runtime', 'global_step'}
    all_keys = sorted([k for k in all_data 
                       if k not in exclude 
                       and not k.endswith('/timestep') 
                       and not k.endswith('/max_episode_len_s')])
    
    n = len(all_keys)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    
    print(f"Plotting all {n} metrics in {nrows}x{ncols} grid...")
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5, nrows * 3))
    axes = np.atleast_1d(axes).flatten()
    
    for i, key in enumerate(all_keys):
        ax = axes[i]
        data_points = sorted(all_data[key], key=lambda x: x[0])
        
        xs, ys = [], []
        for s, v in data_points:
            if isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)):
                xs.append(s)
                ys.append(v)
        
        if len(xs) == 0:
            continue
        
        if len(xs) > 2000:
            idx = np.linspace(0, len(xs) - 1, 2000, dtype=int)
            xs = [xs[j] for j in idx]
            ys = [ys[j] for j in idx]
        
        ax.plot(xs, ys, linewidth=0.4, color='#2196F3', alpha=0.8)
        
        short = key.replace('Episode_Reward/', 'ER/').replace('Episode_Monitor/', 'EM/')
        short = short.replace('Episode/Curriculum/', 'EC/').replace('Episode_Termination/', 'ET/')
        short = short.replace('Episode/Metrics/', 'EMet/')
        if len(short) > 45:
            short = short[:42] + '...'
        ax.set_title(short, fontsize=5, fontfamily='monospace')
        ax.tick_params(labelsize=4)
        ax.grid(True, alpha=0.2)
        
        max_x = max(xs)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1000:.0f}k'))
    
    for i in range(n, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout(pad=0.5)
    output_path = os.path.join(output_dir, 'training_curves_all.png')
    fig.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    print(f"Saved all metrics plot: {output_path}")
    plt.close()


if __name__ == '__main__':
    base = "/home/zxn/humanoid/Instinct/InstinctLab/logs/instinct_rl/h1_parkour"
    
    run_dirs = [
        ("Run 1", "20260603_222926_baseline_v2_offical_motion"),
        ("Run 2", "20260604_184153_baseline_v2_offical_motion_resume_from20260603_222926"),
        ("Run 3", "20260605_103828_baseline_v2_offical_motion_resume_from20260604_184153"),
    ]
    
    output_dir = os.path.join(base, "merged_plots")
    all_data = merge_runs(run_dirs, base)
    
    exclude = {'_step', '_timestamp', '_runtime', 'global_step'}
    n_metrics = len([k for k in all_data if k not in exclude])
    print(f"\nTotal metrics collected: {n_metrics}")
    
    plot_key_metrics(all_data, output_dir)
