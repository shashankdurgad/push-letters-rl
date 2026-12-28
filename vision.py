"""Find every letter on the table from two fixed cameras.

Each camera image is first warped onto the plane of the letters' top faces, giving two aligned top-down pictures. A small
network reads both (so an arm hiding a letter from one camera rarely hides it from the other) and predicts, on a grid:
is a letter centred here, which one, its exact offset, and its angle.
"""
import argparse, math, time
import numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
import glyphs as G
from speller import X0

CAM_W, CAM_H, FOCAL, APERTURE = 1280, 720, 20.0, 20.955
CAMS = {"cam_left": ((X0 + .94, -0.62, 1.15), (X0 + .05, -0.04, 0.0)), "cam_right": ((X0 + .94, 0.62, 1.15), (X0 + .05, 0.04, 0.0))}   # world eye, look-at
RES, STRIDE, U0, V1, GW, GH = 0.002, 4, -0.672, 0.296, 672, 352            # top-down picture: 2 mm pixels, u right, v down from V1
NL = len(G.LETTERS)
FOLD = torch.tensor([2 if c in G.SYMMETRIC else 1 for c in G.LETTERS])      # H, I, N, O, S, X, Z look the same upside down


def project(eye, look, P):
    e, t = np.array(eye, float), np.array(look, float); f = (t - e) / np.linalg.norm(t - e); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f)
    d = P - e; z = d @ f; k = FOCAL / APERTURE * CAM_W
    return np.stack([CAM_W / 2 + k * (d @ r) / z, CAM_H / 2 - k * (d @ u) / z], -1)


def warp_grid(device):
    """sampling grid that turns each camera image into the top-down picture at letter-top height"""
    u, v = U0 + (np.arange(GW) + .5) * RES, V1 - (np.arange(GH) + .5) * RES; uu, vv = np.meshgrid(u, v); P = np.stack([X0 - vv, uu, np.full_like(uu, G.THICK)], -1)
    g = [project(e, l, P) for e, l in CAMS.values()]
    return torch.tensor(np.stack([np.stack([2 * p[..., 0] / CAM_W - 1, 2 * p[..., 1] / CAM_H - 1], -1) for p in g]), dtype=torch.float, device=device)


def rectify(img, grid):
    """(B,2,3,H,W) uint8 -> (B,6,GH,GW) in 0..1"""
    B = len(img); return torch.cat([F.grid_sample(img[:, k].float() / 255, grid[k:k + 1].expand(B, -1, -1, -1), align_corners=False) for k in range(2)], 1)


class Block(nn.Module):
    def __init__(s, i, o, st=1):
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        s.k = nn.Identity() if i == o and st == 1 else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
    def forward(s, x): return F.relu(s.a(x) + s.k(x))


class LetterNet(nn.Module):
    def __init__(s, w=48):
        super().__init__(); s.d1, s.d2, s.d3, s.d4 = Block(6, w, 2), nn.Sequential(Block(w, 2 * w, 2), Block(2 * w, 2 * w)), nn.Sequential(Block(2 * w, 3 * w, 2), Block(3 * w, 3 * w)), nn.Sequential(Block(3 * w, 4 * w, 2), Block(4 * w, 4 * w))
        s.u3, s.u2 = Block(7 * w, 3 * w), Block(5 * w, 3 * w); s.head = nn.Sequential(nn.Conv2d(3 * w, 3 * w, 3, 1, 1), nn.ReLU(True), nn.Conv2d(3 * w, 1 + NL + 4, 1)); nn.init.constant_(s.head[-1].bias[:1], -4.6)
    def forward(s, x):
        a = s.d2(s.d1(x - .4)); b = s.d3(a); c = s.d4(b); up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode="bilinear", align_corners=False)
        b = s.u3(torch.cat([up(c, b), b], 1)); return s.head(s.u2(torch.cat([up(b, a), a], 1)))          # stride 4: 1 heat, 26 letters, 2 offset, 2 angle


def targets(pose, cls, shape):
    """pose (B,n,3) reader frame, NaN = absent; cls (B,n) -> heat map, and per letter its cell"""
    B, n, _ = pose.shape; H, W = shape; c = RES * STRIDE; gx, gy = (pose[..., 0] - U0) / c - .5, (V1 - pose[..., 1]) / c - .5
    ok = ~torch.isnan(gx) & (gx > 0) & (gy > 0) & (gx < W - 1) & (gy < H - 1); gx, gy = gx.nan_to_num(-99), gy.nan_to_num(-99); ix, iy = gx.round().long().clamp(0, W - 1), gy.round().long().clamp(0, H - 1)
    X, Y = torch.arange(W, device=pose.device), torch.arange(H, device=pose.device)
    g = torch.exp(-((X - ix[..., None]) ** 2)[:, :, None, :] / 2.9) * torch.exp(-((Y - iy[..., None]) ** 2)[:, :, :, None] / 2.9)
    return (g * ok[..., None, None]).amax(1), ok, ix, iy, torch.stack([gx - ix, gy - iy], -1)


def loss_fn(o, pose, cls):
    heat, ok, ix, iy, off = targets(pose, cls, o.shape[-2:]); p = o[:, 0].float().sigmoid().clamp(1e-4, 1 - 1e-4); pos = heat > .999
    lh = -(torch.where(pos, (1 - p) ** 2 * p.log(), (1 - heat) ** 4 * p ** 2 * (1 - p).log())).sum() / ok.sum()
    b = torch.arange(len(o), device=o.device)[:, None].expand_as(ix); total = [lh]; f = FOLD.to(o.device)[cls]
    a = pose[..., 2].nan_to_num(0) * f; tgt = torch.stack([a.cos(), a.sin()], -1); L = [0, 0, 0]
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):              # neighbours of the centre learn the same answer
        jx, jy = (ix + dx).clamp(0, o.shape[-1] - 1), (iy + dy).clamp(0, o.shape[-2] - 1); q = o[b, :, jy, jx][ok].float(); w = .4 if dx or dy else 1.
        L[0] += w * F.cross_entropy(q[:, 1:1 + NL], cls[ok]); L[1] += w * F.l1_loss(q[:, 1 + NL:3 + NL], (off - torch.tensor([dx, dy], device=o.device))[ok]); L[2] += w * F.l1_loss(q[:, 3 + NL:], tgt[ok])
    return lh + .5 * L[0] + 2 * L[1] + 2 * L[2], (lh.detach(), L[0].detach(), L[1].detach(), L[2].detach())


@torch.no_grad()
def decode(o, thr=.3, top=26):
    """-> per image, array of (letter index, u, v, yaw, confidence)"""
    o = o.float(); h = o[:, :1].sigmoid(); h = h * (F.max_pool2d(h, 5, 1, 2) == h); B, _, H, W = h.shape; s, k = h.flatten(1).topk(top); y, x = k // W, k % W; b = torch.arange(B, device=o.device)[:, None]
    q = o[b, :, y, x]; c = q[..., 1:1 + NL].argmax(-1); f = FOLD.to(o.device)[c]; g = RES * STRIDE
    r = torch.stack([c.float(), U0 + (x + .5 + q[..., 1 + NL]) * g, V1 - (y + .5 + q[..., 2 + NL]) * g, torch.atan2(q[..., 4 + NL], q[..., 3 + NL]) / f, s], -1).cpu().numpy()
    return [r[i][r[i, :, 4] > thr] for i in range(B)]


@torch.no_grad()
def score(net, X, P, C, bs=32):
    """share of letters found and named right, wrong extra detections per image, position and angle errors"""
    net.eval(); found = tot = extra = 0; E, A = [], []
    for i in range(0, len(X), bs):
        with torch.autocast("cuda", torch.bfloat16): o = net(X[i:i + bs].cuda().float() / 255)
        for r, p, c in zip(decode(o), P[i:i + bs].numpy(), C[i:i + bs].numpy()):
            k = ~np.isnan(p[:, 0]); p, c = p[k], c[k]; tot += len(p); used = set()
            for q, ch in zip(p, c):
                m = [j for j in range(len(r)) if int(r[j, 0]) == ch and np.hypot(*(r[j, 1:3] - q[:2])) < .015 and j not in used]
                if not m: continue
                j = m[0]; used.add(j); found += 1; f = int(FOLD[ch]); E.append(np.hypot(*(r[j, 1:3] - q[:2]))); d = (r[j, 3] - q[2]) * f; A.append(abs((d + math.pi) % (2 * math.pi) - math.pi) / f)
            extra += len(r) - len(used)
    net.train(); E, A = np.array(E) * 1000, np.degrees(A)
    return dict(found=round(found / tot, 4), extra=round(extra / len(X), 3), mm=round(float(np.median(E)), 2), mm95=round(float(np.percentile(E, 95)), 2), deg=round(float(np.median(A)), 2), deg95=round(float(np.percentile(A, 95)), 2))


def main():
    p = argparse.ArgumentParser(); p.add_argument("data", nargs="+"); p.add_argument("--out", default="runs/vision.pt"); p.add_argument("--init"); p.add_argument("--iters", type=int, default=12000); p.add_argument("--bs", type=int, default=24); p.add_argument("--lr", type=float, default=2e-3); a = p.parse_args()
    D = [np.load(f, mmap_mode="r") for f in a.data]; X = torch.cat([torch.from_numpy(np.load(f.replace(".npz", "_x.npy"))) for f in a.data]); P = torch.cat([torch.from_numpy(d["pose"]) for d in D]).float(); C = torch.cat([torch.from_numpy(d["cls"]) for d in D]).long()
    N = len(X); V = max(N // 25, 64); print("pictures", N, tuple(X.shape[1:]), flush=True); torch.manual_seed(0); net = LetterNet().cuda().to(memory_format=torch.channels_last)
    if a.init: net.load_state_dict(torch.load(a.init, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.iters, pct_start=.08); t0 = time.time()
    for it in range(1, a.iters + 1):
        i = torch.randint(0, N - V, (a.bs,)); x = X[i].cuda().float() / 255; q, c = P[i].cuda(), C[i].cuda()
        g = lambda *s: torch.rand(a.bs, *s, 1, 1, device="cuda"); view = lambda t: t.repeat_interleave(3, 1)
        x = (x * (view(g(2)) * .8 + .6) * (g(6) * .3 + .85) + (view(g(2)) - .5) * .16).clamp(0, 1) ** (g(1) * .7 + .65); x = x + .03 * g(1) * torch.randn_like(x)      # brightness, tint, contrast, noise
        with torch.autocast("cuda", torch.bfloat16): o = net(x.to(memory_format=torch.channels_last))
        l, parts = loss_fn(o, q, c); opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sch.step()
        if it % 250 == 0: print(it, f"{time.time()-t0:.0f}s loss {l.item():.3f}", " ".join(f"{float(z):.3f}" for z in parts), flush=True)
        if it % 1000 == 0 or it == a.iters: print("VAL", it, score(net, X[N - V:], P[N - V:], C[N - V:]), flush=True); torch.save(net.state_dict(), a.out)


if __name__ == "__main__": main()
