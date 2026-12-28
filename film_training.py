"""Record many training worlds at once, with an untrained and a trained policy, for the training shot of the video.

    python film_training.py runs/best.pt runs/worlds.npz --worlds 160 --seconds 12
"""
import argparse
import numpy as np, torch
import glyphs as G
from core import make_actor
from push_env import PushEnv
p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("--worlds", type=int, default=160); p.add_argument("--seconds", type=float, default=12); a = p.parse_args()
out = {}
for name, ck in (("before", None), ("after", a.ckpt)):
    e = PushEnv(a.worlds, seed=3, level=1.0, fixed_level=True); o = e.get_observations(); torch.manual_seed(1); A = make_actor(o["policy"].shape[1], "cuda:0", ck); Q, R, W = [], [], []
    if ck is None: A.obs_normalizer = torch.nn.Identity()
    for t in range(int(a.seconds * 10)):
        with torch.inference_mode(): u = A(o)
        if ck is None: u = u + 0.8 * torch.randn_like(u)                       # training starts from random actions of this size
        Q.append(e.qpos.view(a.worlds, -1, 7).cpu().numpy().copy()); R.append(e.moc[:, 0].cpu().numpy().copy())
        o, _, _, _ = e.step(u.clamp(-1, 1)); W.append(e.last_info["good"].cpu().numpy())
    out.update({name + "_q": np.array(Q, np.float32), name + "_rod": np.array(R, np.float32), name + "_good": np.array(W)}); print(name, "letters placed:", int(np.sum(W)), flush=True)
np.savez(a.out, lid=e.lid.cpu().numpy(), sym=e.sym.cpu().numpy(), **out)
