"""Evaluate a checkpoint, and save top-down traces of a few episodes for drawing."""
import argparse, json, numpy as np, torch, glyphs as G
from push_env import PushEnv
from core import hover_jitter, make_actor
p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--envs", type=int, default=2304); p.add_argument("--level", type=float, default=1.0)
p.add_argument("--out"); p.add_argument("--jitter", type=int, default=1); p.add_argument("--traces", type=int, default=18)
a = p.parse_args()
env = PushEnv(a.envs, level=a.level, fixed_level=True, seed=123)
obs = env.get_observations()
act = make_actor(obs["policy"].shape[1], "cuda:0", a.ckpt)
N = a.envs; first = torch.zeros(N, dtype=torch.bool, device="cuda:0"); res = {k: torch.zeros(N, device="cuda:0") for k in ("good", "clean", "pos", "yaw", "moved", "steps")}
tr = []
with torch.inference_mode():
    for t in range(env.max_episode_length):
        if a.out:
            k = a.traces
            tr.append(torch.cat([env.L[:k], env.Ly[:k, None], env.O[:k].reshape(k, -1), env.Oy[:k], env.moc[:k, 0], (~first[:k]).float()[:, None]], -1).cpu().numpy())
        obs, r, d, _ = env.step(hover_jitter(act(obs).clamp(-1, 1), env.Pz) if a.jitter else act(obs))
        i = env.last_info; new = i["done"] & ~first
        for key in res: res[key][new] = i[key][new].float()
        first |= i["done"]
L = env.lid
print(json.dumps(dict(n=N, level=a.level, placed=round(res["good"].mean().item(), 4), clean=round(res["clean"].mean().item(), 4),
      per_clean={c: round(res["clean"][L == j].mean().item(), 3) for j, c in enumerate(G.LETTERS)}, sec_median=res["steps"][res["good"] > 0].median().item() / 10,
      fail_moved=round((res["moved"] > .03).float().mean().item(), 4), fail_timeout=round((res["steps"] >= env.max_episode_length).float().mean().item(), 4))))
if a.out:
    np.savez(a.out, tr=np.stack(tr), lid=L[:a.traces].cpu().numpy(), goal=env.goal_yaw[:a.traces].cpu().numpy())
