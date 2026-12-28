"""Spell the phrase in a light CPU simulator: the real blocks and policy, with bare push-rods instead of arms."""
import argparse, json, math, sys, time
import mujoco, numpy as np, torch
import glyphs as G
from core import DT, SUB, PH, Z_UP, make_actor
from speller import HOME, Speller, jumble, plan_lines

def scene(chars):
    b = ""
    for k, c in enumerate(chars):
        M, com, I = G.inertia(c)
        g = "".join(f'<geom type="box" pos="{x} {y} 0" size="{hx} {hy} {G.THICK/2}" euler="0 0 {math.degrees(a)}" friction="0.2 0.005 0.0001"/>' for x, y, hx, hy, a in G.boxes(c))
        b += f'<body name="l{k}" pos="{k*.1} 2 {G.THICK/2}"><freejoint/><inertial pos="{com[0]} {com[1]} 0" mass="{M}" diaginertia="{I[0]} {I[1]} {I[2]}"/>{g}</body>'
    rods = "".join(f'<body name="r{a}" mocap="true" pos="{HOME[a][0]} {HOME[a][1]} {Z_UP}"><geom type="cylinder" size="{G.PUSHER_R} {PH}" friction="0.4 0.005 0.0001"/></body>' for a in (0, 1))
    return f'<mujoco><option timestep="{DT}" iterations="20" integrator="implicitfast" cone="pyramidal"/><worldbody><geom type="plane" size="3 3 .1" friction="0.5 0.005 0.0001"/>{b}{rods}</worldbody></mujoco>'

def run(ckpt, seed, max_s=600, verbose=False, trace=None, text="HAPPY HOLIDAYS", spare=""):
    torch.set_num_threads(1); actor = make_actor(NUM, "cpu", ckpt)
    table = text.upper().replace(" ", "") + spare.upper(); S = Speller(actor, plan_lines(text, table), seed, log=(print if verbose else None), table=table); rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_string(scene(S.chars)); d = mujoco.MjData(m); n = S.n
    P = jumble(n, S.slots, rng); q = d.qpos.reshape(n, 7)
    q[:, :2], q[:, 2] = P[:, :2], G.THICK / 2; q[:, 3], q[:, 4:6], q[:, 6] = np.cos(P[:, 2] / 2), 0, np.sin(P[:, 2] / 2)
    rod = np.c_[HOME, [Z_UP, Z_UP]]; tr = []; most = 0
    for t in range(int(max_s * 10)):
        q = d.qpos.reshape(n, 7); pose = np.c_[q[:, :2], 2 * np.arctan2(q[:, 6], q[:, 3])]
        if trace: tr.append(np.r_[pose.ravel(), rod.ravel()])
        new = S.step(pose, rod); most = max(most, int(S.placed.sum()))
        if S.done: break
        for k in range(SUB):
            d.mocap_pos[:] = rod + (new - rod) * (k + 1) / SUB; mujoco.mj_step(m, d)
        rod = new
    if trace: np.savez(trace, tr=np.array(tr), chars=S.chars, slots=S.slots, n=n)
    return dict(miss=S.miss, seed=seed, spelled=S.done, placed=int(S.placed.sum()), most=most, sim_s=round(t / 10), missing="".join(S.chars[i] for i in range(n) if not S.placed[i]), **S.stats)

NUM = None
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--text", default="HAPPY HOLIDAYS"); p.add_argument("--spare", default="", help="extra blocks on the table that the phrase does not need"); p.add_argument("--seeds", default="0:8"); p.add_argument("--max_s", type=float, default=600)
    p.add_argument("--miss", action="store_true"); p.add_argument("--trace"); p.add_argument("--verbose", action="store_true"); p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args(); NUM = torch.load(a.ckpt, map_location="cpu", weights_only=True)["actor_state_dict"]["mlp.0.weight"].shape[1]
    s0, s1 = map(int, a.seeds.split(":")); t0 = time.time()
    if a.trace or a.verbose:
        r = run(a.ckpt, s0, a.max_s, a.verbose, a.trace, a.text, a.spare); print(*r.pop('miss'), sep='\n'); print(json.dumps(r))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(a.jobs) as pool:
            R = [r.get() for r in [pool.apply_async(run, (a.ckpt, s, a.max_s, False, None, a.text, a.spare)) for s in range(s0, s1)]]
        M = [m for r in R for m in r.pop("miss")]
        for r in R: print(json.dumps(r))
        if a.miss:
            for m in M[:60]: print(m)
        print(f"SPELLED {sum(r['spelled'] for r in R)}/{len(R)}  mean placed {np.mean([r['placed'] for r in R]):.1f}/{len(a.text.replace(' ', '') + a.spare)}  wall {time.time()-t0:.0f}s")
