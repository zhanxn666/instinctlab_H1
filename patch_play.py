import sys
import re

with open("scripts/instinct_rl/play.py", "r") as f:
    text = f.read()

new_text = text.replace(
    'obs, rewards, dones, infos = env.step(actions)',
    'obs, rewards, dones, infos = env.step(actions)\n            if timestep % 10 == 0: print(f"Timestep {timestep}: Max action range: {actions.abs().max().item():.3f}, Mean commands: {env.unwrapped.command_manager.get_command(\'base_velocity\').abs().mean().item():.3f}")'
)

with open("scripts/instinct_rl/play.py", "w") as f:
    f.write(new_text)

