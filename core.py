"""What the policy sees and how its action moves the rod. Shared by training and by the two-arm demo.

Everything is in the goal frame: the target slot is the origin and the letter should end upright there.
"""
import math
import torch
import glyphs as G

NOBS = 5                                         # how many neighbouring blocks the policy sees
SUB, DT = 10, 0.01                               # physics sub-steps per 10 Hz control step
Z_DOWN, Z_UP, PH = 0.025, 0.066, 0.020           # rod centre heights, rod half length
V_DOWN, V_UP, VZ = 0.015, 0.030, 0.021           # metres per control step
KP = torch.tensor([(sx * G.CELL_W / 2, sy * G.CELL_H / 2) for sx in (-1, 0, 1) for sy in (-1, 0, 1) if sx or sy])
HALF = torch.tensor([G.CELL_W / 2, G.CELL_H / 2])


def rot(v, a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def box_closest(p, c, h, a):
    """Vector from point p to the nearest point of box(centre c, half h, yaw a); zero when inside."""
    q = rot(p - c, -a)
    return rot(torch.minimum(torch.maximum(q, -h), h) - q, a)


def letter_vec(p, L, Ly, boxes):
    """Vector from p to the nearest point on the letter."""
    c = rot(boxes[..., :2], Ly[:, None]) + L[:, None]
    v = box_closest(p[:, None], c, boxes[..., 2:4], boxes[..., 4] + Ly[:, None])
    i = v.norm(dim=-1).argmin(1)
    return v[torch.arange(len(v), device=v.device), i]


def obstacle_dist(p, O, Oy):
    return box_closest(p[:, None], O, HALF.to(p.device), Oy).norm(dim=-1).min(1).values


def crowd(p, O, Oy, every=False):
    """How tight it is: vectors from points p (N,k,2) to the nearest neighbouring block, or to every one."""
    v = box_closest(p[:, :, None], O[:, None], HALF.to(p.device), Oy[:, None])
    if not every: v = v.gather(2, v.norm(dim=-1).argmin(2)[..., None, None].expand(-1, -1, 1, 2))
    return (v / 0.03 * (v.norm(dim=-1, keepdim=True) < 0.09)).reshape(len(p), -1)


def build_obs(L, Ly, goal_yaw, boxes, shape, P, Pz, O, Oy, present, ob0, last_a, tfrac):
    # A letter that reads the same upside down is described as if it were the right way up, so there is only one case to learn.
    Ly, goal_yaw = wrap(Ly - goal_yaw), torch.zeros_like(goal_yaw)
    N = len(L)
    kp = KP.to(L.device)
    err = wrap(Ly - goal_yaw)
    kpw = rot(kp[None], Ly[:, None]) + L[:, None]
    kpg = rot(kp[None], goal_yaw[:, None])
    near = letter_vec(P, L, Ly, boxes)
    rel, m = P - L, present[..., None]
    o = torch.cat([
        L / 0.1, torch.sin(err)[:, None], torch.cos(err)[:, None], err[:, None] * 3, (L / 0.01).clamp(-3, 3),
        rel / 0.1, rot(rel, -Ly) / 0.05, ((Pz - Z_DOWN) / (Z_UP - Z_DOWN))[:, None], (Pz > 0.045).float()[:, None],
        near / 0.05, (near.norm(dim=-1) / 0.05)[:, None],
        ((kpw - P[:, None]) / 0.1).reshape(N, -1), ((kpg - kpw) / 0.05).reshape(N, -1), shape,
        ((O - P[:, None]).clamp(-.4, .4) / 0.1 * m).reshape(N, -1), ((O - L[:, None]).clamp(-.4, .4) / 0.1 * m).reshape(N, -1),
        torch.sin(2 * Oy) * present, torch.cos(2 * Oy) * present, present, ((O - ob0) / 0.02 * m).reshape(N, -1),
        last_a, tfrac[:, None], crowd(kpw, O, Oy), crowd(P[:, None], O, Oy, every=True)], -1)
    return torch.nan_to_num(o).clamp(-10, 10)


def rod_target(a, P, Pz, L, Ly, boxes, O, Oy, lim=0.45):
    """Clamped action -> (dx, dy, dz) of the rod for this control step. The rod only comes down on clear table."""
    up = Pz > 0.0465
    tgt = (P + a[:, :2] * torch.where(up, V_UP, V_DOWN)[:, None]).clamp(-lim, lim)
    clear = torch.minimum(letter_vec(P, L, Ly, boxes).norm(dim=-1), obstacle_dist(P, O, Oy)) > G.PUSHER_R + 0.002
    go_up = (a[:, 2] > 0) | (up & ~clear)
    dz = (torch.where(go_up, Z_UP, Z_DOWN) - Pz).clamp(-VZ, VZ)
    drop = up & (dz < 0)                                                       # come straight down: sliding while dropping can land on a block's edge and fling it
    return torch.cat([torch.where(drop[:, None], torch.zeros_like(P), tgt - P), dz[:, None]], -1)


def hover_jitter(a, Pz, scale=0.3):
    """Training explores with noise; without it the rod can hover forever just short of clear table. Jitter only while lifted."""
    return torch.where((Pz > 0.05)[:, None], a + scale * torch.randn_like(a), a).clamp(-1, 1)


def make_actor(num_obs, device, ckpt=None):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    net = MLPModel(TensorDict({"policy": torch.zeros(1, num_obs, device=device)}, batch_size=[1]), {"actor": ["policy"]}, "actor", 3,
                   hidden_dims=[512, 512, 256], activation="elu", obs_normalization=True,
                   distribution_cfg=dict(class_name="GaussianDistribution", init_std=0.8, std_type="log", std_range=[0.05, 1.2])).to(device)
    if ckpt:
        net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["actor_state_dict"])
    return net.eval()
