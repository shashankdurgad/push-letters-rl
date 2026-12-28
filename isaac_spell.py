"""Two UR5e arms spell the phrase in Isaac Sim (PhysX): learned pushing, scripted planning, scripted IK.

    ./iso.sh isaac_spell.py --ckpt runs/a1/model_1000.pt --num_envs 8 --viz none --out runs/spell
With --vision the planner and policy only ever see what the two cameras see.
"""
import argparse, io, json, math, os, sys, time
import numpy as np, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--num_envs", type=int, default=4); p.add_argument("--max_s", type=float, default=500)
p.add_argument("--seed", type=int, default=0); p.add_argument("--text", default="HAPPY HOLIDAYS"); p.add_argument("--spare", default="", help="extra blocks on the table that the phrase does not need"); p.add_argument("--out", default="runs/spell"); p.add_argument("--vision", default="", help="letter-finder weights: use the two cameras instead of the simulator's own block poses"); add_launcher_args(p); a = p.parse_args()
a.ckpt, a.out = os.path.abspath(os.path.join(os.path.dirname(__file__), a.ckpt)), os.path.abspath(os.path.join(os.path.dirname(__file__), a.out))
a.enable_cameras = bool(a.vision)
import isaaclab.sim as sim_utils
from core import Z_UP, make_actor
from scene import HZ, Table
from speller import HOME, Speller, jumble, layout, plan_lines
TABLE = a.text.upper().replace(" ", "") + a.spare.upper(); LINES = plan_lines(a.text, TABLE)          # fails early, with a reason, if it cannot be spelled
SUBS = 12


def main(cfg):
    chars, slots, n, E = TABLE, layout(LINES)[1], len(TABLE), a.num_envs
    T = Table(cfg, chars, E, cameras=bool(a.vision))
    actor = make_actor(torch.load(a.ckpt, map_location="cpu", weights_only=True)["actor_state_dict"]["mlp.0.weight"].shape[1], "cpu", a.ckpt)
    S = [Speller(actor, LINES, a.seed + e, table=chars) for e in range(E)]
    T.place(np.stack([jumble(n, slots, np.random.default_rng(a.seed + e)) for e in range(E)]))
    rod = np.repeat(np.c_[HOME, [Z_UP, Z_UP]][None], E, 0); print(f"arms home, error {1000*T.settle(rod).max():.1f} mm", flush=True)
    if a.vision:
        from tracker import Eyes
        eyes = Eyes(os.path.join(os.path.dirname(os.path.abspath(__file__)), a.vision), chars, E)
    film = []; jam, fin, true_ok, rec, seen, track, eye_err, t0 = {}, np.full(E, -1), np.zeros(E, bool), [], [], [], [], time.time()
    good = lambda e, p: all(any(chars[i] == c and np.hypot(*(p[i, :2] - q)) < .010 for i in range(n)) for c, q in zip(S[e].want, slots))
    for t in range(int(a.max_s * 10)):
        true, _ = T.poses()
        if a.vision:
            T.sim.render(); T.s.update(0.0); img = T.images(); pose = eyes.look(img, rod); seen.append(pose.astype(np.float32)); eye_err.append(np.array([[min(np.hypot(*(pose[e, i, :2] - true[e, j, :2])) for j in range(n) if chars[j] == chars[i]) for i in range(n)] for e in range(E)]))
            if t % 2 == 0:                                                    # keep small copies of the left camera's view for the video
                for e in range(E): b = io.BytesIO(); Image.fromarray(img[e, 0].permute(1, 2, 0).cpu().numpy()).resize((640, 360)).save(b, "JPEG", quality=85); film.append(np.frombuffer(b.getvalue(), np.uint8))
        else: pose = true
        new = np.stack([rod[e] if (abs(pose[e]) > 5).any() else S[e].step(pose[e], rod[e]) for e in range(E)])      # wait at home until every block has been seen once
        for e in range(E):
            if S[e].done and fin[e] < 0: fin[e] = t; true_ok[e] = good(e, true[e])
        if (fin >= 0).all() and t > fin.max() + 20: break
        for j in range(SUBS):
            for k in (0, 1):
                dq, ep, ew = T.ik(k, T.world(rod[:, k] + (new[:, k] - rod[:, k]) * (j + 1) / SUBS)); dq = dq.clamp(-.03, .03); q = T.arms[k].data.joint_pos.torch
                T.arms[k].set_joint_position_target_index(target=q + dq); T.arms[k].set_joint_velocity_target_index(target=dq * HZ * .9)
            T.step()
            if j % 2 == 1: rec.append(torch.cat([T.poses()[1]] + [T.arms[k].data.body_link_pose_w.torch for k in (0, 1)], 1).clone())  # every env: the letters, then 7 links per arm
        rod = new; err = []
        for k in (0, 1):
            _, e_, w_ = T.ik(k, T.world(rod[:, k])); err.append(e_)
            for e in np.flatnonzero((e_ > .02).cpu().numpy()):
                if (e, k) not in jam: jam[(e, k)] = t; print(f"JAM t={t/10} env{e} arm{k} err {1000*e_[e]:.0f}mm tilt {w_[e]:.2f} rod {np.round(rod[e], 3).tolist()}", flush=True)
        track.append(float(torch.stack(err).mean()))
        if t % 100 == 99: print(f"t={t/10:.0f}s placed {[int(x.placed.sum()) for x in S]} rod error {1000*np.mean(track[-100:]):.1f} mm" + (f"  eyes median {1000*np.median(eye_err[-100:]):.1f} mm, 99% {1000*np.percentile(eye_err[-100:], 99):.1f}" if a.vision else "") + f"  {t/10/(time.time()-t0):.2f}x realtime", flush=True)
    R = [dict(env=e, spelled=bool(fin[e] >= 0), really=bool(true_ok[e]), placed=int(S[e].placed.sum()), sim_s=float(fin[e] / 10), missing="".join(chars[i] for i in range(n) if not S[e].placed[i]), **S[e].stats) for e in range(E)]
    for r in R: print("RESULT", json.dumps(r))
    print(f"SPELLED {sum(r['really'] for r in R)}/{E} mean placed {np.mean([r['placed'] for r in R]):.1f}/{n}", flush=True)
    np.savez(a.out + ".npz", rec=torch.stack(rec).cpu().numpy().astype(np.float32), chars=chars, text=a.text.upper(), slots=slots, fps=60, origin=T.org.cpu().numpy(), links=T.arms[0].body_names, fin=fin, seen=np.array(seen))
    if film: np.savez(a.out + "_cam.npz", data=np.concatenate(film), end=np.cumsum([len(f) for f in film]), envs=E, every=2)



cfg = sim_utils.SimulationCfg(dt=1 / HZ, device=a.device)
with launch_simulation(cfg, a): main(cfg)
