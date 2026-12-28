"""Batched letter-pushing environment (MuJoCo Warp) for rsl_rl.

One world = one letter to place + 5 other blocks (already-placed neighbours / clutter) + one cylindrical pusher.
Coordinates are goal-centred: the letter's slot is the origin, upright. Control 10 Hz.
Action: (vx, vy, lift). The pusher may lift over blocks, and can only come down on clear table.
"""
import math
import numpy as np
import mujoco, mujoco_warp as mjw, torch, warp as wp
from tensordict import TensorDict
import glyphs as G

from core import NOBS, SUB, DT, Z_DOWN, Z_UP, PH, KP, rot, wrap, box_closest, letter_vec, build_obs, rod_target


@wp.kernel
def _advance(p: wp.array2d(dtype=wp.vec3), d: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    p[i, 0] = p[i, 0] + d[i]


def _xml():
    ob = "".join(f'<body name="o{k}" pos="{1+k} 0 {G.THICK/2}"><freejoint/><geom type="box" size="{G.CELL_W/2} {G.CELL_H/2} {G.THICK/2}" density="450" friction="0.2 0.005 0.0001"/></body>' for k in range(NOBS))
    lb = "".join(f'<geom type="box" size="0.01 0.01 {G.THICK/2}" density="600" friction="0.2 0.005 0.0001"/>' for _ in range(G.NBOX))
    return f'''<mujoco><option timestep="{DT}" iterations="20" ls_iterations="20" integrator="implicitfast" cone="pyramidal"/>
<worldbody><geom type="plane" size="3 3 .1" friction="0.5 0.005 0.0001"/>
<body name="letter" pos="0 0 {G.THICK/2}"><freejoint/>{lb}</body>{ob}
<body name="pusher" mocap="true" pos="-0.1 0 {Z_UP}"><geom type="cylinder" size="{G.PUSHER_R} {PH}" friction="0.4 0.005 0.0001"/></body>
</worldbody></mujoco>'''


class PushEnv:
    def __init__(self, num_envs, device="cuda:0", seed=0, level=0.0, fixed_level=False, max_steps=130, letters=None, noise=1.0):
        self.num_envs, self.device, self.num_actions, self.max_episode_length = num_envs, device, 3, max_steps
        self.cfg = {"max_steps": max_steps}
        self.level, self.fixed_level = level, fixed_level
        wp.init()
        torch.manual_seed(seed)
        N, D = num_envs, device
        m = mujoco.MjModel.from_xml_string(_xml()); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        self.m, self.d = mjw.put_model(m), mjw.put_data(m, d, nworld=N, nconmax=90, njmax=360)
        pool = letters or G.LETTERS
        self.lid = torch.tensor([G.LETTERS.index(pool[i % len(pool)]) for i in range(N)], device=D)
        L = self.lid.cpu().numpy()
        B = np.stack([G.padded_boxes(c) for c in G.LETTERS]).astype(np.float32)
        self.boxes = torch.tensor(B, device=D)[self.lid]                       # N,6,5
        self.sym = torch.tensor([c in G.SYMMETRIC for c in G.LETTERS], device=D)[self.lid]
        self.shape = torch.tensor(G.SHAPES, device=D)[self.lid]
        # per-world letter shape
        def tile(name, dtype):
            a = np.repeat(getattr(self.m, name).numpy()[:1], N, 0).copy(); return a, dtype
        def put(name, a, dtype):
            setattr(self.m, name, wp.array(a.astype(np.float32), dtype=dtype, device=D))
        s = slice(1, 1 + G.NBOX)
        gp, _ = tile("geom_pos", 0); gs, _ = tile("geom_size", 0); gq, _ = tile("geom_quat", 0)
        rb, _ = tile("geom_rbound", 0); ab, _ = tile("geom_aabb", 0); fr, _ = tile("geom_friction", 0)
        b = B[L]
        gp[:, s, 0], gp[:, s, 1], gp[:, s, 2] = b[..., 0], b[..., 1], 0
        gs[:, s, 0], gs[:, s, 1], gs[:, s, 2] = b[..., 2], b[..., 3], G.THICK / 2
        gq[:, s] = 0; gq[:, s, 0], gq[:, s, 3] = np.cos(b[..., 4] / 2), np.sin(b[..., 4] / 2)
        rb[:, s] = np.linalg.norm(gs[:, s], axis=-1); ab[:, s, 0] = 0; ab[:, s, 1] = gs[:, s]
        rng = np.random.default_rng(seed)
        fr[:, 0, 0] = rng.uniform(0.3, 0.8, N)                                 # table
        fr[:, -1, 0] = rng.uniform(0.2, 0.6, N)                                # pusher
        I = [G.inertia(c) for c in G.LETTERS]; ms = rng.uniform(0.7, 1.4, N)
        bm, _ = tile("body_mass", 0); bi, _ = tile("body_inertia", 0); bp, _ = tile("body_ipos", 0); bq, _ = tile("body_iquat", 0)
        bw, _ = tile("body_invweight0", 0); dw, _ = tile("dof_invweight0", 0); bs, _ = tile("body_subtreemass", 0)
        bm[:, 1] = np.array([i[0] for i in I])[L] * ms; bs[:, 1] = bm[:, 1]
        bi[:, 1] = np.stack([i[2] for i in I])[L] * ms[:, None]
        bp[:, 1, :2] = np.stack([i[1] for i in I])[L]; bp[:, 1, 2] = 0
        bq[:, 1] = (1, 0, 0, 0)
        bw[:, 1, 0] = 1 / bm[:, 1]; bw[:, 1, 1] = (1 / bi[:, 1]).mean(-1)
        dw[:, :3] = bw[:, 1, :1]; dw[:, 3:6] = bw[:, 1, 1:]
        for n, a, t in (("geom_pos", gp, wp.vec3), ("geom_size", gs, wp.vec3), ("geom_quat", gq, wp.quat), ("geom_rbound", rb, float),
                        ("geom_aabb", ab, wp.vec3), ("geom_friction", fr, wp.vec3), ("body_mass", bm, float), ("body_inertia", bi, wp.vec3),
                        ("body_ipos", bp, wp.vec3), ("body_iquat", bq, wp.quat), ("body_invweight0", bw, wp.vec2), ("dof_invweight0", dw, float),
                        ("body_subtreemass", bs, float)):
            if n in ("geom_quat", "body_iquat"):                               # model stores wxyz in warp quats already as-is
                pass
            put(n, a, t)
        self.delta = wp.zeros(N, dtype=wp.vec3, device=D)
        with wp.ScopedCapture() as cap:
            for _ in range(SUB):
                wp.launch(_advance, dim=N, inputs=[self.d.mocap_pos, self.delta])
                mjw.step(self.m, self.d)
        self.graph = cap.graph
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.warm, self.moc, self.dT = wp.to_torch(self.d.qacc_warmstart), wp.to_torch(self.d.mocap_pos), wp.to_torch(self.delta)
        self.kp = KP.to(D); self.noise = noise
        self.cmd = torch.zeros(N, 3, device=D); self.off = torch.zeros(N, 3, device=D); self.bias = torch.zeros(N, 3, device=D)
        self.episode_length_buf = torch.zeros(N, dtype=torch.long, device=D)
        self.goal_yaw = torch.zeros(N, device=D); self.last_a = torch.zeros(N, 3, device=D)
        self.ob0 = torch.zeros(N, NOBS, 2, device=D); self.present = torch.zeros(N, NOBS, device=D)
        self.phi = torch.zeros(N, device=D); self.reach = torch.zeros(N, device=D); self.obd = torch.zeros(N, device=D)
        self.succ_ema = torch.full((len(G.LETTERS),), 0.0, device=D)
        self.stat = {k: torch.zeros(len(G.LETTERS), device=D) for k in ("n", "ok", "clean")}
        self.reset_idx(torch.ones(N, dtype=torch.bool, device=D))
        self._state()
        self._potentials(init=torch.ones(N, dtype=torch.bool, device=D))

    # ---- state -------------------------------------------------------------------------------------------
    def _state(self):
        q = self.qpos.view(self.num_envs, 1 + NOBS, 7)
        yaw = torch.atan2(2 * (q[..., 3] * q[..., 6] + q[..., 4] * q[..., 5]), 1 - 2 * (q[..., 5] ** 2 + q[..., 6] ** 2))
        self.L, self.Ly, self.O, self.Oy = q[:, 0, :2], yaw[:, 0], q[:, 1:, :2], yaw[:, 1:]
        self.P, self.Pz = self.cmd[:, :2], self.cmd[:, 2]                      # where the rod was told to be; an arm is never exactly there
        self.err_yaw = wrap(self.Ly - self.goal_yaw)
        self.kpw = rot(self.kp[None], self.Ly[:, None]) + self.L[:, None]
        self.kpg = rot(self.kp[None], self.goal_yaw[:, None])
        v = letter_vec(self.P, self.L, self.Ly, self.boxes)
        self.near, self.sdf = v, v.norm(dim=-1)

    # ---- reset -------------------------------------------------------------------------------------------
    def reset_idx(self, mask):
        ids = mask.nonzero().squeeze(-1)
        n = len(ids)
        if n == 0:
            return
        D, K = self.device, 32
        U = lambda *s: torch.rand(*s, device=D)
        half = torch.tensor([G.CELL_W / 2, G.CELL_H / 2], device=D)
        R = 0.0445                                                             # letter half-diagonal + margin
        far = torch.stack([1.0 + torch.arange(NOBS, device=D) * 0.2, torch.zeros(NOBS, device=D)], -1)
        O = far[None].repeat(n, 1, 1); Oy = torch.zeros(n, NOBS, device=D); placed = torch.zeros(n, NOBS, dtype=torch.bool, device=D)
        side = torch.where(U(n) < .5, 1., -1.)
        z = torch.zeros(n, device=D)
        a = U(n) < .7; O[:, 0] = torch.where(a[:, None], torch.stack([side * G.PITCH, z], -1), O[:, 0]); placed[:, 0] = a
        u = U(n); b, c = u < .35, (u >= .35) & (u < .65)
        O[:, 1] = torch.where(b[:, None], torch.stack([-side * G.PITCH, z], -1), O[:, 1])
        rowoff = torch.stack([torch.where(U(n) < .5, 1., -1.) * G.PITCH / 2, torch.where(U(n) < .5, 1., -1.) * G.ROW_PITCH], -1)
        O[:, 1] = torch.where(c[:, None], rowoff, O[:, 1]); placed[:, 1] = b | c
        e, off, rs = (U(n) < .55) & ~c, torch.where(U(n) < .5, 0., .5) * G.PITCH, torch.where(U(n) < .5, 1., -1.) * G.ROW_PITCH      # part of the row above or below
        O[:, 2] = torch.where(e[:, None], torch.stack([off, rs], -1), O[:, 2]); O[:, 3] = torch.where(e[:, None], torch.stack([off - G.PITCH, rs], -1), O[:, 3]); placed[:, 2] = placed[:, 3] = e
        O = O + placed[..., None] * (U(n, NOBS, 2) - .5) * 0.008; Oy = placed * (U(n, NOBS) - .5) * 0.14
        # letter start, clear of placed neighbours
        lev = self.level
        dist = U(n, K) * (0.04 + 0.26 * lev); th = U(n, K) * 2 * math.pi
        cand = torch.stack([dist * th.cos(), dist * th.sin()], -1)
        dO = box_closest(cand[:, :, None], O[:, None, :2], half, torch.zeros(1, device=D)).norm(dim=-1).min(-1).values
        ok = dO > R
        pick = (ok.float() + 1e-3 * U(n, K)).argmax(1); ar = torch.arange(n, device=D)
        L = torch.where(ok[ar, pick][:, None], cand[ar, pick], torch.zeros(n, 2, device=D))
        Ly = (2 * U(n) - 1) * math.pi * (0.1 + 0.9 * lev)
        # a quarter start wedged: close to the slot, askew, right beside the neighbours
        wd = U(n) < 0.25 * lev; d2, t2, y2 = U(n, K) * 0.08, U(n, K) * 2 * math.pi, (2 * U(n, K) - 1) * 1.2; c2 = torch.stack([d2 * t2.cos(), d2 * t2.sin()], -1)
        kp = rot(self.kp[None, None], y2[:, :, None]) + c2[:, :, None]; gap = box_closest(kp[:, :, :, None], O[:, None, None, :], half, Oy[:, None, None, :]).norm(dim=-1).amin((-1, -2))
        ok2 = (gap > 0.002) & ((c2[:, :, None] - O[:, None]).norm(dim=-1).amin(-1) > 0.052); p2 = (ok2.float() + 1e-3 * U(n, K)).argmax(1); wd = wd & ok2[ar, p2]
        L = torch.where(wd[:, None], c2[ar, p2], L); Ly = torch.where(wd, y2[ar, p2], Ly)
        # clutter, clear of everything
        for k in range(NOBS):
            want = ~placed[:, k] & (U(n) < 0.6)
            r = 0.10 + 0.25 * U(n, K); t = U(n, K) * 2 * math.pi
            cd = torch.stack([r * t.cos(), r * t.sin()], -1)
            others = torch.cat([O, L[:, None], torch.zeros(n, 1, 2, device=D)], 1)
            dd = (cd[:, :, None] - others[:, None]).norm(dim=-1)
            dd[:, :, k] = 9
            ok = dd.min(-1).values > 0.082
            pk = (ok.float() + 1e-3 * U(n, K)).argmax(1); good = want & ok[ar, pk]
            O[:, k] = torch.where(good[:, None], cd[ar, pk], O[:, k]); Oy[:, k] = torch.where(good, U(n) * 2 * math.pi, Oy[:, k])
        mix = U(n, NOBS).argsort(1); O, Oy = O.gather(1, mix[..., None].expand(-1, -1, 2)), Oy.gather(1, mix)                       # no slot of the input means anything special
        self.ob0[ids] = O; self.present[ids] = (O[..., 0] < 0.9).float()
        sym = self.sym[ids]
        self.goal_yaw[ids] = torch.where(sym & (Ly.abs() > math.pi / 2), torch.full_like(Ly, math.pi), torch.zeros_like(Ly))
        q = torch.zeros(n, 1 + NOBS, 7, device=D); q[:, :, 2] = G.THICK / 2
        q[:, 0, :2], q[:, 1:, :2] = L, O
        ya = torch.cat([Ly[:, None], Oy], 1); q[..., 3], q[..., 6] = torch.cos(ya / 2), torch.sin(ya / 2)
        self.qpos[ids] = q.view(n, -1); self.qvel[ids] = 0; self.warm[ids] = 0
        r = 0.05 + 0.12 * U(n); t = U(n) * 2 * math.pi
        self.moc[ids, 0] = torch.stack([L[:, 0] + r * t.cos(), L[:, 1] + r * t.sin(), torch.full_like(r, Z_UP)], -1)
        self.cmd[ids] = self.moc[ids, 0]; self.off[ids] = 0; self.bias[ids] = torch.randn(n, 3, device=D) * torch.tensor([.0008, .0008, .010], device=D)
        self.episode_length_buf[ids] = 0; self.last_a[ids] = 0

    def _potentials(self, init=None):
        e = (self.kpw - self.kpg).norm(dim=-1).mean(1)
        phi = 12 * (1 - torch.tanh(e / 0.12)) + 6 * (1 - torch.tanh(e / 0.015))
        reach = self.sdf.clamp(max=0.2)
        obd = ((self.O - self.ob0).norm(dim=-1) * self.present).sum(1)
        old = self.phi, self.reach, self.obd
        if init is not None:
            old = tuple(torch.where(init, n, o) for n, o in zip((phi, reach, obd), old))
        self.phi, self.reach, self.obd = phi, reach, obd
        return e, phi - old[0], old[1] - reach, obd - old[2]

    # ---- api ---------------------------------------------------------------------------------------------
    def get_observations(self):
        self._state()
        n = lambda x, s: x + self.noise * (s * torch.randn_like(x))            # what a camera would report: slightly wrong, differently each time
        O = n(self.O, 0.0006) + self.noise * self.bias[:, None, :2]
        o = build_obs(n(self.L, 0.0006) + self.noise * self.bias[:, :2], n(self.Ly, 0.010) + self.noise * self.bias[:, 2], self.goal_yaw, self.boxes, self.shape, self.P, self.Pz, O, n(self.Oy, 0.010), self.present, self.ob0,
                      self.last_a, self.episode_length_buf / self.max_episode_length)
        return TensorDict({"policy": o}, batch_size=[self.num_envs])

    def step(self, a):
        a = a.clamp(-1, 1)
        self.cmd = self.cmd + rod_target(a, self.P, self.Pz, self.L, self.Ly, self.boxes, self.O, self.Oy)
        self.off = 0.8 * self.off + self.noise * 0.0009 * torch.randn_like(self.off)
        self.dT[:] = (self.cmd + self.off - self.moc[:, 0]) / SUB
        wp.capture_launch(self.graph)
        self.last_a = a.clone(); self.episode_length_buf += 1
        self._state()
        e, dphi, dreach, dobd = self._potentials()
        pos = self.L.norm(dim=-1)
        vel = self.qvel[:, :2].norm(dim=-1)
        moved = ((self.O - self.ob0).norm(dim=-1) * self.present).max(1).values
        good = (pos < 0.005) & (self.err_yaw.abs() < math.radians(4)) & (vel < 0.03)
        clean = good & (moved < 0.006)
        bad = (pos > 0.42) | (self.qpos[:, 2] > 0.04) | ~torch.isfinite(self.qpos).all(1) | (moved > 0.03)
        r = dphi + 8 * dreach - 220 * dobd - 0.03 - 0.01 * (a[:, :2] - 0).square().sum(-1) + good * (3 + 9 * clean.float()) - 6 * bad.float()
        r = torch.nan_to_num(r).clamp(-15, 25)
        tout = self.episode_length_buf >= self.max_episode_length
        done = good | bad | tout
        # stats per letter
        w = done.float()
        self.stat["n"].index_add_(0, self.lid, w); self.stat["ok"].index_add_(0, self.lid, w * good); self.stat["clean"].index_add_(0, self.lid, w * clean)
        self.last_info = dict(done=done, good=good, clean=clean, pos=pos.clone(), yaw=self.err_yaw.abs().clone(), moved=moved.clone(), steps=self.episode_length_buf.clone())
        self.reset_idx(done)
        self._state(); self._potentials(init=done)
        extras = {"time_outs": tout & ~good & ~bad}
        return self.get_observations(), r, done.long(), extras

    def pop_stats(self):
        s = {k: v.cpu().numpy().copy() for k, v in self.stat.items()}
        for v in self.stat.values():
            v.zero_()
        return s
