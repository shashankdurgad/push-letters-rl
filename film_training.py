"""Record training worlds for the video, and measure how good the policy was at each point of its training.

    python film_training.py wall runs/wall.npz --worlds 16640 --stage 0:none --stage 1.1:runs/d1/model_350.pt --stage 4.8:runs/f1_2350.pt
    python film_training.py curve runs/curve.json --stage ...          # success rate of every checkpoint, all on the hardest setting
A stage is hours:checkpoint; "none" is the untrained policy, which moves at random.
"""
import argparse, json
import numpy as np, torch
from core import make_actor
from push_env import PushEnv
p = argparse.ArgumentParser(); p.add_argument("mode", choices=["wall", "curve"]); p.add_argument("out"); p.add_argument("--worlds", type=int, default=16640); p.add_argument("--seconds", type=float, default=6); p.add_argument("--warm", type=float, default=0, help="seconds to run before recording starts"); p.add_argument("--stage", action="append", required=True); a = p.parse_args()


def actor(ck, n):
    """a policy from any point of training; inputs added after it was saved get zero weight"""
    A = make_actor(n, "cuda:0")
    if ck == "none": A.obs_normalizer = torch.nn.Identity(); return A
    s = torch.load(ck, map_location="cuda:0", weights_only=True)["actor_state_dict"]; w = s["mlp.0.weight"].shape[1]
    A.load_state_dict({k: torch.cat([v, (torch.ones if "std" in k or "var" in k else torch.zeros)(*v.shape[:-1], n - w, device=v.device)], -1) if v.ndim and v.shape[-1] == w and w < n and ("0.weight" in k or "normalizer" in k) else v for k, v in s.items()}); return A.eval()


out, curve, per = {}, [], min(a.worlds, 8320)
for si, s in enumerate(a.stage):
    hours, ck = s.split(":", 1); parts, tot = [], np.zeros(3)
    for b in range(a.worlds // per):                                          # as many worlds per batch as one machine trained with
        e = PushEnv(per, seed=3 + b, level=1.0, fixed_level=True); o = e.get_observations(); torch.manual_seed(1 + b); A = actor(ck, o["policy"].shape[1]); Q, R, W = [], [], []; e.pop_stats()
        for t in range(int((a.warm + a.seconds) * 10)):
            with torch.inference_mode(): u = A(o)
            if ck == "none": u = u + 0.8 * torch.randn_like(u)                  # training starts from random actions of this size
            if a.mode == "wall" and t >= a.warm * 10: Q.append(e.qpos.view(per, -1, 7).half().cpu().numpy()); R.append(e.moc[:, 0].half().cpu().numpy())
            o, _, _, _ = e.step(u.clamp(-1, 1))
            if a.mode == "wall" and t >= a.warm * 10: W.append(e.last_info["good"].cpu().numpy())
        k = e.pop_stats(); tot += [k["n"].sum(), k["ok"].sum(), k["clean"].sum()]; lid = e.lid.cpu().numpy(); del e; torch.cuda.empty_cache()
        if a.mode == "wall": parts.append((np.array(Q), np.array(R), np.array(W), lid))
    r = dict(hours=float(hours), ckpt=ck, tries=int(tot[0]), placed=round(tot[1] / tot[0], 4), clean=round(tot[2] / tot[0], 4)); curve.append(r); print(json.dumps(r), flush=True)
    if a.mode == "wall": out.update({f"q{si}": np.concatenate([x[0] for x in parts], 1), f"rod{si}": np.concatenate([x[1] for x in parts], 1), f"good{si}": np.concatenate([x[2] for x in parts], 1), "lid": np.concatenate([x[3] for x in parts])})
if a.mode == "wall": np.savez(a.out, stages=json.dumps(curve), **out)
else: json.dump(curve, open(a.out, "w"))
