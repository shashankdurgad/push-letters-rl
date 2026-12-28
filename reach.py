"""Where can a Franka put a vertical push-rod tip? One env per (x, y, table height), damped least squares IK."""
import argparse, os, numpy as np, torch
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument("--rod", type=float, default=0.1834); add_launcher_args(p); a = p.parse_args()
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, instantiate, replace
from isaaclab.utils.math import matrix_from_quat
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
@configclass
class S(InteractiveSceneCfg):
    robot = replace(FRANKA_PANDA_HIGH_PD_CFG, prim_path="{ENV_REGEX_NS}/Robot")
def main(cfg):
    X, Y, Z = np.arange(.20, .86, .04), np.arange(-.60, .61, .05), [0.0, .06]
    g = np.stack(np.meshgrid(Z, X, Y, indexing="ij"), -1).reshape(-1, 3)
    sim = sim_utils.SimulationContext(cfg); c = S(num_envs=len(g), env_spacing=2.0); s = instantiate(c); sim.reset(); r = s["robot"]
    D = a.device; T = torch.tensor(g[:, [1, 2, 0]], dtype=torch.float, device=D)
    jn, bn = r.joint_names, r.body_names
    J = [jn.index(f"panda_joint{i}") for i in range(1, 8)]; b = bn.index("panda_hand"); h = bn.index("panda_hand")
    lim = r.data.joint_pos_limits.torch[0, J]; print("LIMITS", np.round(lim.cpu().numpy(), 2).tolist())
    q0 = r.data.default_joint_pos.torch.clone(); org = s.env_origins; jb = b - 1 if r.is_fixed_base else b
    def fk(q):
        qq = q0.clone(); qq[:, J] = q
        r.write_joint_position_to_sim_index(position=qq); r.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(qq))
        sim.step(render=False); s.update(cfg.dt)
        P = r.data.body_link_pose_w.torch[:, b]; R = matrix_from_quat(P[:, 3:7]); Jc = r.data.body_link_jacobian_w.torch[:, jb][:, :, J]
        return P[:, :3] - org, R, Jc
    x, R, _ = fk(q0[:, J]); hp = r.data.body_link_pose_w.torch[0, h, :3] - org[0]
    print("TCP at zero pose", x[0].tolist(), "hand", hp.tolist(), "R", np.round(R[0].cpu().numpy(), 2).tolist())
    best = torch.full((len(g),), 9., device=D); bq = torch.zeros(len(g), 7, device=D); torch.manual_seed(0)
    down = torch.tensor([0, 0, -1.], device=D)
    for trial in range(6):
        q = lim[:, 0] + (lim[:, 1] - lim[:, 0]) * (0.2 + 0.6 * torch.rand(len(g), 7, device=D)); mid = lim.mean(1)
        for it in range(120):
            x, R, Jc = fk(q); ax = R[:, :, 2]; off = ax * a.rod; tip = x + off
            Jv = Jc[:, :3] + torch.linalg.cross(Jc[:, 3:].transpose(1, 2), off[:, None].expand(-1, 7, -1), dim=-1).transpose(1, 2)
            ep = T - tip; ew = torch.linalg.cross(ax, down.expand_as(ax), dim=-1); ew = torch.where((ax @ down < 0)[:, None], ew / ew.norm(dim=-1, keepdim=True).clamp(min=1e-3), ew)
            e = torch.cat([ep.clamp(-.1, .1), .3 * ew.clamp(-.5, .5)], -1); JJ = torch.cat([Jv, .3 * Jc[:, 3:]], 1)
            A = JJ @ JJ.transpose(1, 2) + 1e-4 * torch.eye(6, device=D); pin = JJ.transpose(1, 2) @ torch.linalg.inv(A)
            dq = (pin @ e[..., None])[..., 0]; nul = -0.05 * (q - mid); dq = dq + nul - (pin @ (JJ @ nul[..., None]))[..., 0]
            q = torch.minimum(torch.maximum(q + dq.clamp(-.25, .25), lim[:, 0] + .03), lim[:, 1] - .03)
        err = ep.norm(dim=-1) + .1 * torch.acos((ax @ down).clamp(-1, 1)); imp = err < best; best[imp] = err[imp]; bq[imp] = q[imp]
    E = best.cpu().numpy().reshape(len(Z), len(X), len(Y))
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "reach_franka.npz"), E=E, X=X, Y=Y, Z=Z, q=bq.cpu().numpy())
    for i, z in enumerate(Z):
        print(f"TABLE z={z}  rows x, cols y {Y[0]:.2f}..{Y[-1]:.2f}  (# = vertical rod tip within 4 mm)")
        for k, xx in enumerate(X): print(f"  x={xx:.2f} " + "".join("#" if e < .008 else "." for e in E[i, k]))
cfg = sim_utils.SimulationCfg(dt=1e-4, device=a.device)
with launch_simulation(cfg, a): main(cfg)
