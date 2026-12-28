"""Evaluate a checkpoint, and save top-down traces of a few episodes for drawing."""
import argparse, json, numpy as np, torch, glyphs as G
from push_env import PushEnv
from rsl_rl.models import MLPModel
p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--envs", type=int, default=2304); p.add_argument("--level", type=float, default=1.0)
p.add_argument("--out"); p.add_argument("--traces", type=int, default=18)
a = p.parse_args()
env = PushEnv(a.envs, level=a.level, fixed_level=True, seed=123)
obs = env.get_observations()
act = MLPModel(obs, {"actor": ["policy"]}, "actor", 3, hidden_dims=[512, 512, 256], activation="elu", obs_normalization=True,
               distribution_cfg=dict(class_name="GaussianDistribution", init_std=0.8, std_type="log", std_range=[0.05, 1.2])).to("cuda:0")
act.load_state_dict(torch.load(a.ckpt, map_location="cuda:0", weights_only=True)["actor_state_dict"]); act.eval()
N = a.envs; first = torch.zeros(N, dtype=torch.bool, device="cuda:0"); res = {k: torch.zeros(N, device="cuda:0") for k in ("good", "clean", "pos", "yaw", "moved", "steps")}
tr = []
with torch.inference_mode():
    for t in range(env.max_episode_length):
        if a.out:
            k = a.traces
            tr.append(torch.cat([env.L[:k], env.Ly[:k, None], env.O[:k].reshape(k, -1), env.Oy[:k], env.moc[:k, 0], (~first[:k]).float()[:, None]], -1).cpu().numpy())
        obs, r, d, _ = env.step(act(obs, stochastic_output=False) if "stochastic_output" in act.forward.__code__.co_varnames else act(obs))
        i = env.last_info; new = i["done"] & ~first
        for key in res: res[key][new] = i[key][new].float()
        first |= i["done"]
L = env.lid
print(json.dumps(dict(n=N, level=a.level, placed=round(res["good"].mean().item(), 4), clean=round(res["clean"].mean().item(), 4),
      per_clean={c: round(res["clean"][L == j].mean().item(), 3) for j, c in enumerate(G.LETTERS)}, sec_median=res["steps"][res["good"] > 0].median().item() / 10,
      fail_moved=round((res["moved"] > .05).float().mean().item(), 4), fail_timeout=round((res["steps"] >= env.max_episode_length).float().mean().item(), 4))))
if a.out:
    np.savez(a.out, tr=np.stack(tr), lid=L[:a.traces].cpu().numpy(), goal=env.goal_yaw[:a.traces].cpu().numpy())
