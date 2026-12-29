# Push letters with RL

Two UR5e arms push jumbled letter blocks across a table until they spell a phrase you choose.
The pushing skill is learned with reinforcement learning, trained locally on two **Dell Pro Max with GB10** desktops.

![HAPPY HOLIDAYS spelled by the two arms](media/happy_holidays.jpg)

## Results

**In Isaac Sim, with both arms and using only the two cameras:** 16 of 16 runs spelled the phrase, each from a different jumble.

| Phrase | Spelled | Time in the simulation |
|---|---|---|
| HAPPY HOLIDAYS | 8/8 | 121 to 283 s |
| TRAINED LOCALLY, with a spare Q and X on the table | 8/8 | 133 to 292 s |

**In the light simulator** (same policy and planner, bare push-rods, exact block positions, 400 s limit), on layouts not used while tuning:

| Phrase | Spelled |
|---|---|
| HAPPY HOLIDAYS | 88/96 |
| SEASONS GREETINGS | 93/96 |
| TRAINED LOCALLY | 90/96 |
| THE QUICK BROWN FOX | 94/96 |
| Random strings, 2 to 6 letters | 68/68 |
| Random strings, 7 to 12 letters | 98/98 |
| Random strings, 13 to 18 letters | 26/26 |

So expect roughly 1 long phrase in 20 to fail, usually because a letter slid out of reach or got wedged between others.

**Training:** 4.8 hours for the push policy, about 1.1 billion steps. The first 1.1 hours ran on one GB10 (8,320 worlds) and the rest on two
(16,640 worlds, about 87,000 steps per second in total). In the hardest practice setting the final policy places about 90% of letters, and 83% without disturbing a neighbour;
the planner retries the rest.

The same hardest setting, tried with the policy as it was at four points of its training:

| Hours trained | Letters placed |
|---|---|
| 0 | 0% |
| 0.5 | 11% |
| 1.1 | 83% |
| 4.8 | 90% |

![All 16,640 practice worlds; a tile lights up when its letter lands](media/training_worlds.jpg)

Part of the jump between 0.5 and 1.1 hours comes from changes to the practice worlds and to what the policy sees, not only from more training.

The letter finder is typically 0.2 mm off and misses about 1% of letters per picture; tracking over time covers the gaps.

Everything here is simulation. Nothing has been tried on real arms.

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
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) worlds, each with one letter to place and up to five
other blocks it must not disturb. Letters start at any rotation, and the difficulty rises as the policy improves.
A letter counts as placed within 5 mm and 4 degrees of its slot, and as *clean* if no other block moved more than 6 mm.

## Trained models

Both are in [`models/`](models) and on [Hugging Face](https://huggingface.co/shashankdurgad/push-letters-rl).

| File | What it is | Size |
|---|---|---|
| `push_policy.pt` | the push policy (476,000 weights) and the critic it trained with | 3.8 MB |
| `letter_finder.pt` | the letter finder (3.7 million weights) | 14.8 MB |

```
./desk.sh models/push_policy.pt --text "HELLO WORLD" --seeds 0:24       # spell it in the light simulator, on the CPU
./iso.sh isaac_spell.py --ckpt models/push_policy.pt --vision models/letter_finder.pt --text "HELLO WORLD" --spare QX --device cpu --viz none
./run.sh more --envs 8320 --init models/push_policy.pt --level 1        # keep training from it
```

## Run it

```
./run.sh push --envs 8320 --iters 9000                                  # train the push policy on one machine
RANK=0 HEAD=<address of machine 0> ./run_two.sh push --envs 8320        # or on two at once; same command with RANK=1 on the other
./desk.sh runs/push/model_1000.pt --text "HELLO WORLD" --seeds 0:24     # spell it in a light simulator without arms
./iso.sh make_images.py --num_envs 32 --count 9600 --device cpu --viz none --out runs/img0
python random_phrases.py runs/push/model_1000.pt                        # success rate on random strings
python vision.py runs/img0.npz                                          # train the letter finder
./iso.sh isaac_spell.py --ckpt runs/push/model_1000.pt --vision runs/vision.pt --text "HELLO WORLD" --spare QX --device cpu --viz none
./iso.sh render.py --run runs/spell.npz --out renders/v1                # path-traced frames of a recorded run
```

## Files

- `glyphs.py`: chunky block letters built from boxes, with mass and inertia
- `push_env.py`, `core.py`, `train.py`, `rollout.py`: the batched training environment, PPO training (rsl_rl) with an automatic curriculum, evaluation
- `speller.py`: the planner: rows, slots, routes, two-arm sequencing, retries
- `desk_sim.py`, `phrases.sh`, `random_phrases.py`, `draw.py`: arm-free simulator, benchmarks, and top-down drawings of its runs
- `vision.py`, `tracker.py`, `make_images.py`: the letter finder, its tracking, and its training pictures
- `scene.py`, `robots.py`, `isaac_spell.py`: the Isaac Sim table with both arms
- `film_training.py`: replays the policy from any point of its training in 16,640 worlds, or measures how good it was
- `render.py`, `render_worlds.py`, `stage.py`, `shots*.json`, `wall.json`: the path-traced shots
- `cut.py`, `edit.json`, `soundtrack.py`: titles, grade, sound and the final cut
- `reach.py`: which table positions an arm can reach with an upright push-rod
- `run.sh`, `desk.sh`, `iso.sh`: launchers; they expect this folder next to an Isaac Lab 3.0 checkout with its `.venv`

## Credit

The video's music was generated on the same machines with [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) (MIT). The two computers in the scene are a simple model made for this project. The Dell logo is a trademark of Dell Inc.; its artwork is not part of this repository, and the scene renders without it.

The idea comes from [push-alphabet](https://github.com/ehehee/push-alphabet), where a hand-coded planner does the pushing.
This project shares no code with it.

## Licence

Code and trained models: [MIT](LICENSE).
