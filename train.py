import argparse, json, os, time, torch, numpy as np
import glyphs as G
from push_env import PushEnv
from rsl_rl.runners import OnPolicyRunner
p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=8192); p.add_argument("--iters", type=int, default=3000); p.add_argument("--name", default="run")
p.add_argument("--resume"); p.add_argument("--init", help="start from the weights of a policy that saw fewer neighbours"); p.add_argument("--level", type=float, default=0.0); p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--gamma", type=float, default=0.985); p.add_argument("--ent", type=float, default=0.003); p.add_argument("--seed", type=int, default=0); p.add_argument("--fixed", action="store_true")
a = p.parse_args()
net = lambda dist: dict(class_name="MLPModel", hidden_dims=[512, 512, 256], activation="elu", obs_normalization=True, **({"distribution_cfg": dict(class_name="GaussianDistribution", init_std=0.8, std_type="log", std_range=[0.05, 1.2])} if dist else {}))
cfg = dict(seed=a.seed, num_steps_per_env=24, save_interval=50, obs_groups={"actor": ["policy"], "critic": ["policy"]}, logger="tensorboard", check_for_nan=False,
           actor=net(True), critic=net(False),
           algorithm=dict(class_name="PPO", num_learning_epochs=5, num_mini_batches=6, learning_rate=a.lr, schedule="adaptive", gamma=a.gamma, lam=0.95, entropy_coef=a.ent,
                          desired_kl=0.012, max_grad_norm=1.0, optimizer="adam", value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                          normalize_advantage_per_mini_batch=False, share_cnn_encoders=False, rnd_cfg=None, symmetry_cfg=None))
env = PushEnv(a.envs, seed=a.seed, level=a.level, fixed_level=a.fixed)
log = os.path.join("runs", a.name); os.makedirs(log, exist_ok=True)
R = OnPolicyRunner(env, cfg, log_dir=log, device="cuda:0")
if a.resume:
    R.load(a.resume)
if a.init:
    from core import NOBS
    ck = torch.load(a.init, map_location="cuda:0", weights_only=False); w0, w1 = ck["actor_state_dict"]["mlp.0.weight"].shape[1], 87 + 9 * NOBS; k0 = (w0 - 87) // 9
    src, new, i, j = [], [], 0, 0                                          # new input index <- old input index
    for size, per in ((83, 0), (0, 2), (0, 2), (0, 1), (0, 1), (0, 1), (0, 2), (4, 0)):
        for k in range(size + per * NOBS):
            src.append(i + k if k < size + per * k0 else i + size + per * (k0 - 1) + k % max(per, 1)); new.append(k >= size + per * k0)
        i += size + per * k0
    assert i == w0 and len(src) == w1; src, new = torch.tensor(src, device="cuda:0"), torch.tensor(new, device="cuda:0")
    for part, m in (("actor_state_dict", R.alg.actor), ("critic_state_dict", R.alg.critic)):
        sd = ck[part]
        for key, v in sd.items():
            if v.ndim and v.shape[-1] == w0: v = v[..., src]; sd[key] = torch.where(new, torch.zeros_like(v), v) if key == "mlp.0.weight" else v
        m.load_state_dict(sd)
orig, t0, hist = R.logger.log, time.time(), []
def hook(*ar, **kw):
    it = kw["it"]
    if it % 10 == 9:
        s = env.pop_stats(); n = np.maximum(s["n"], 1); ok, cl = s["ok"] / n, s["clean"] / n
        tot = s["clean"].sum() / max(s["n"].sum(), 1)
        rec = dict(it=it, t=round(time.time() - t0), level=round(env.level, 3), ok=round(float(s["ok"].sum() / max(s["n"].sum(), 1)), 3), clean=round(float(tot), 3),
                   worst=G.LETTERS[int(cl.argmin())] + f":{cl.min():.2f}", per="".join(f"{c}{int(100*x)} " for c, x in zip(G.LETTERS, cl)),
                   std=round(float(kw["action_std"].mean()), 3), lr=round(kw["learning_rate"], 6), sps=int(24 * a.envs / (kw["collect_time"] + kw["learn_time"])))
        print(json.dumps(rec), flush=True); open(os.path.join(log, "progress.jsonl"), "a").write(json.dumps(rec) + "\n")
        if not env.fixed_level and tot > 0.70:
            env.level = min(1.0, env.level + 0.05)
R.logger.log = hook
R.learn(a.iters)
