# Push letters with RL

Two UR5e arms push jumbled letter blocks across a table until they spell a phrase you choose.
The pushing skill is learned with reinforcement learning, trained locally on NVIDIA GB10 (DGX Spark class) machines.

Work in progress: the full-alphabet policy and the letter finder are still training, so there are no results here yet.

## What it can spell

Any phrase of A-Z, up to two rows of nine letters, as long as every letter it needs is on the table (20 blocks at most).
Spare blocks are ignored, or pushed aside if they sit where the text goes. A phrase that cannot be spelled is refused with the reason.

## How it works

| Layer | Method |
|---|---|
| Find each letter from two fixed cameras | small network trained on Isaac Sim pictures |
| Choose which letter goes to which slot, which arm moves it, and a clear route | scripted |
| Push one letter to a target, around other blocks | **one PPO policy for the whole alphabet** |
| Move the arms so the push-rod follows the policy | scripted inverse kinematics |

The policy controls only the tip of a push-rod (`vx, vy, lift`) at 10 Hz. It sees the letter's shape as a small picture
and its collision boxes, not its name. It trains in thousands of parallel
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) worlds, each with one letter to place and up to three
other blocks it must not disturb. Letters start at any rotation, and the difficulty rises as the policy improves.
A letter counts as placed within 5 mm and 4 degrees of its slot, and as *clean* if no other block moved more than 6 mm.

## Run it

```
./run.sh push --envs 8320 --iters 9000                                  # train the push policy
./desk.sh runs/push/model_1000.pt --text "HELLO WORLD" --seeds 0:24     # spell it in a light simulator without arms
./iso.sh make_images.py --num_envs 32 --count 9600 --device cpu --viz none --out runs/img0
python vision.py runs/img0.npz                                          # train the letter finder
./iso.sh isaac_spell.py --ckpt runs/push/model_1000.pt --vision runs/vision.pt --text "HELLO WORLD" --spare QX --device cpu --viz none
./iso.sh render.py --run runs/spell.npz --out renders/v1                # path-traced frames of a recorded run
```

## Files

- `glyphs.py`: chunky block letters built from boxes, with mass and inertia
- `push_env.py`, `core.py`, `train.py`, `rollout.py`: the batched training environment, PPO training (rsl_rl) with an automatic curriculum, evaluation
- `speller.py`: the planner: rows, slots, routes, two-arm sequencing, retries
- `desk_sim.py`, `draw.py`: arm-free simulator and top-down drawings of its runs
- `vision.py`, `tracker.py`, `make_images.py`: the letter finder, its tracking, and its training pictures
- `scene.py`, `robots.py`, `isaac_spell.py`: the Isaac Sim table with both arms
- `render.py`, `shots.json`: the video
- `reach.py`: which table positions an arm can reach with an upright push-rod
- `run.sh`, `desk.sh`, `iso.sh`: launchers; they expect this folder next to an Isaac Lab 3.0 checkout with its `.venv`

## Credit

The idea comes from [push-alphabet](https://github.com/ehehee/push-alphabet), where a hand-coded planner does the pushing.
This project shares no code with it.
