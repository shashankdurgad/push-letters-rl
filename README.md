# Push letters with RL

Two robot arms push jumbled letter blocks across a table until they spell **HAPPY HOLIDAYS**.
The pushing skill is learned with reinforcement learning, trained locally on NVIDIA GB10 (DGX Spark class) machines.

Work in progress.

## How it works

| Layer | Method |
|---|---|
| Choose which letter goes to which slot, and which arm moves it | scripted |
| Push one letter into its slot, around other blocks | **one PPO policy for all nine distinct letters** |
| Move the arms so the push-rod follows the policy | scripted inverse kinematics |

The policy controls only the tip of a push-rod (`vx, vy, lift`) at 10 Hz. It trains in thousands of parallel
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) worlds, each with one letter to place and up to three
other blocks it must not disturb. Letters start at any rotation, and the difficulty rises as the policy improves.
A letter counts as placed within 5 mm and 4 degrees of its slot, and as *clean* if no other block moved more than 6 mm.

## Files

- `glyphs.py`: chunky block letters built from boxes, with mass and inertia
- `push_env.py`: the batched training environment
- `train.py`: PPO training (rsl_rl) with an automatic curriculum
- `rollout.py`: evaluate a checkpoint
- `reach.py`: which table positions an arm can reach with an upright push-rod (Isaac Lab)
- `run.sh`, `iso.sh`: launchers; they expect this folder next to an Isaac Lab 3.0 checkout with its `.venv`

## Credit

The idea comes from [push-alphabet](https://github.com/ehehee/push-alphabet), where a hand-coded planner does the pushing.
This project shares no code with it.
