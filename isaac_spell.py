"""Two UR5e arms spell the phrase in Isaac Sim (PhysX): learned pushing, scripted planning, scripted IK.

    ./iso.sh isaac_spell.py --ckpt runs/a1/model_1000.pt --num_envs 8 --viz none --out runs/spell
World frame: table top z = 0, arm bases at x = 0, reader sits at +x looking back at the arms.
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isaaclab.app import add_launcher_args, launch_simulation
p = argparse.ArgumentParser(); p.add_argument("--ckpt", required=True); p.add_argument("--num_envs", type=int, default=4); p.add_argument("--max_s", type=float, default=500)
p.add_argument("--seed", type=int, default=0); p.add_argument("--text", default="HAPPY HOLIDAYS"); p.add_argument("--spare", default="", help="extra blocks on the table that the phrase does not need"); p.add_argument("--out", default="runs/spell"); p.add_argument("--photo", action="store_true"); add_launcher_args(p); a = p.parse_args()
a.ckpt, a.out = os.path.abspath(os.path.join(os.path.dirname(__file__), a.ckpt)), os.path.abspath(os.path.join(os.path.dirname(__file__), a.out))
a.enable_cameras = a.photo
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, instantiate, replace
from isaaclab.utils.math import matrix_from_quat
import glyphs as G
from core import PH, Z_UP, make_actor
from robots import UR5E_CFG
from speller import HOME, Speller, jumble, layout, plan_lines
TABLE = a.text.upper().replace(" ", "") + a.spare.upper(); LINES = plan_lines(a.text, TABLE)          # fails early, with a reason, if it cannot be spelled

ROD, X0, BASE_Y, HZ, SUBS = 0.24, 0.42, 0.32, 120, 12
COL = {c: [(.80, .08, .10), (.05, .42, .20), (.93, .70, .12), (.93, .92, .88)][k % 4] for k, c in enumerate(G.LETTERS)}


def letter_usd(ch):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "assets"); os.makedirs(d, exist_ok=True); path = f"{d}/letter_{ch}_{os.getpid()}.usda"
    st = Usd.Stage.CreateNew(path); UsdGeom.SetStageMetersPerUnit(st, 1); UsdGeom.SetStageUpAxis(st, "Z")
    r = UsdGeom.Xform.Define(st, "/Letter"); st.SetDefaultPrim(r.GetPrim()); UsdPhysics.RigidBodyAPI.Apply(r.GetPrim())
    M, com, I = G.inertia(ch); m = UsdPhysics.MassAPI.Apply(r.GetPrim())
    m.CreateMassAttr(M); m.CreateCenterOfMassAttr(Gf.Vec3f(*com, 0)); m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(x) for x in I])); m.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))
    mat = UsdShade.Material.Define(st, "/Letter/mat"); pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim()); pm.CreateStaticFrictionAttr(.45); pm.CreateDynamicFrictionAttr(.4); pm.CreateRestitutionAttr(0.)
    for k, (x, y, hx, hy, yaw) in enumerate(G.boxes(ch)):
        c = UsdGeom.Cube.Define(st, f"/Letter/b{k}"); c.CreateSizeAttr(1.0); UsdPhysics.CollisionAPI.Apply(c.GetPrim()); c.CreateDisplayColorAttr([Gf.Vec3f(*COL[ch])])
        c.AddTranslateOp().Set(Gf.Vec3d(x, y, 0)); c.AddRotateZOp().Set(math.degrees(yaw)); c.AddScaleOp().Set(Gf.Vec3f(2 * hx, 2 * hy, G.THICK))
        UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(mat, materialPurpose="physics")
    st.Save(); return path


def static(name, shape, pos, color, coll=True, **kw):
    return AssetBaseCfg(prim_path="{ENV_REGEX_NS}/" + name, init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
                        spawn=shape(visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=.5), collision_props=sim_utils.CollisionPropertiesCfg() if coll else None, **kw))


@configclass
class SceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2200.0))
    table = static("Table", sim_utils.CuboidCfg, (0.42, 0, -0.03), (.30, .20, .13), size=(1.15, 1.7, 0.06))


def arm(k):
    s = -1 if k == 0 else 1
    return replace(UR5E_CFG, prim_path="{ENV_REGEX_NS}/Arm%d" % k, init_state=replace(UR5E_CFG.init_state, pos=(0, s * BASE_Y, 0)))


def main(cfg):
    chars, slots = TABLE, layout(LINES)[1]; n, E, D = len(chars), a.num_envs, a.device
    c = SceneCfg(num_envs=E, env_spacing=4.0, replicate_physics=True); usd = {ch: letter_usd(ch) for ch in set(chars)}
    for k in (0, 1):
        setattr(c, f"arm{k}", arm(k))
        # push-rod and its holder are extra shapes on the last wrist link
        for nm, r, h, z, col in (("rod", G.PUSHER_R, 0.12, ROD - 0.06, (.85, .85, .87)), ("holder", 0.026, 0.115, 0.0625, (.08, .08, .09))):
            setattr(c, f"{nm}{k}", AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Arm%d/wrist_3_link/%s" % (k, nm), init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, z)),
                    spawn=sim_utils.CylinderCfg(radius=r, height=h, axis="Z", collision_props=sim_utils.CollisionPropertiesCfg(), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col, metallic=.6, roughness=.3),
                    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.4, dynamic_friction=.4))))
    for i, ch in enumerate(chars):
        setattr(c, f"L{i}", RigidObjectCfg(prim_path="{ENV_REGEX_NS}/L%d" % i, spawn=sim_utils.UsdFileCfg(usd_path=usd[ch], rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, max_depenetration_velocity=0.5)),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3 + .1 * (i % 5), -.5 + .1 * (i // 5), G.THICK / 2))))
    sim = sim_utils.SimulationContext(cfg); s = instantiate(c); sim.reset(); s.reset(); dt = 1 / HZ
    arms = [s["arm0"], s["arm1"]]; org = s.env_origins; b = arms[0].body_names.index("wrist_3_link"); jb = b - 1 if arms[0].is_fixed_base else b
    actor = make_actor(torch.load(a.ckpt, map_location="cpu", weights_only=True)["actor_state_dict"]["mlp.0.weight"].shape[1], "cpu", a.ckpt)
    S = [Speller(actor, LINES, a.seed + e, table=TABLE) for e in range(E)]
    P = np.stack([jumble(n, slots, np.random.default_rng(a.seed + e)) for e in range(E)])
    zero6 = torch.zeros(E, 6, device=D)
    for i in range(n):                                                       # reader frame (u,v,yaw) -> world
        yw = torch.tensor(P[:, i, 2] + math.pi / 2, dtype=torch.float, device=D); L = s[f"L{i}"]; ps = L.data.default_root_pose.torch.clone(); q = ps[:, 3:7] * 0
        qi = 3 if L.data.default_root_pose.torch[0, 6] > .5 else 0           # quaternion order used by this Isaac Lab (xyzw or wxyz)
        ps[:, 0], ps[:, 1], ps[:, 2] = X0 - torch.tensor(P[:, i, 1], device=D), torch.tensor(P[:, i, 0], device=D).float(), G.THICK / 2; ps[:, :3] += org
        q[:, qi] = torch.cos(yw / 2); q[:, 2 if qi == 3 else 3] = torch.sin(yw / 2); ps[:, 3:7] = q
        L.write_root_pose_to_sim_index(root_pose=ps); L.write_root_velocity_to_sim_index(root_velocity=zero6)
    Rt = torch.tensor([[0., -1, 0], [-1, 0, 0], [0, 0, -1]], device=D)
    q0 = torch.tensor([[-.3, -1.7, 2.0, -1.87, -1.57, 0.], [math.pi + .3, -1.44, -2.0, 1.87, 1.57, 0.]], device=D)      # mirror-image poses: both elbows lean outward
    qd = [q0[k].expand(E, 6).clone() for k in (0, 1)]
    def ik(k, q, tip, solve=False):
        """one damped least squares step from the arm's measured pose to the wanted rod-tip centre"""
        P_ = arms[k].data.body_link_pose_w.torch[:, b]; R = matrix_from_quat(P_[:, 3:7]); J = arms[k].data.body_link_jacobian_w.torch[:, jb][:, :, :6]
        ep = tip + torch.tensor([0, 0, ROD - PH], device=D) - (P_[:, :3] - org)
        ew = .5 * sum(torch.linalg.cross(R[:, :, m], Rt[:, m].expand(E, 3), dim=-1) for m in range(3))
        A = J @ J.transpose(1, 2) + 1e-5 * torch.eye(6, device=D)
        return (J.transpose(1, 2) @ torch.linalg.solve(A, torch.cat([ep, ew], -1)[..., None]))[..., 0], ep.norm(dim=-1), ew.norm(dim=-1)
    world = lambda r: torch.tensor(np.stack([X0 - r[..., 1], r[..., 0], r[..., 2]], -1), dtype=torch.float, device=D)
    rod = np.repeat(np.c_[HOME, [Z_UP, Z_UP]][None], E, 0)
    for k in (0, 1):                                                         # settle both arms at home
        for _ in range(250):
            arms[k].write_joint_position_to_sim_index(position=qd[k]); arms[k].write_joint_velocity_to_sim_index(velocity=zero6); arms[k].set_joint_position_target_index(target=qd[k])
            s.write_data_to_sim(); sim.step(render=False); s.update(dt); dq, ep, ew = ik(k, qd[k], world(rod[:, k])); qd[k] = qd[k] + dq.clamp(-.1, .1)
        print(f"arm{k} home error {ep.max()*1000:.1f} mm {ew.max():.3f} rad", flush=True)
    def poses(raw=False):
        X = torch.stack([s[f"L{i}"].data.root_link_pose_w.torch for i in range(n)], 1)
        if raw: return X
        R = matrix_from_quat(X[..., 3:7].reshape(-1, 4)).view(E, n, 3, 3); x = X[..., :3] - org[:, None]
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0]) - math.pi / 2
        return torch.stack([x[..., 1], X0 - x[..., 0], (yaw + math.pi) % (2 * math.pi) - math.pi], -1).cpu().numpy(), X
    jam = {}; fin, rec, track, t0 = np.full(E, -1), [], [], time.time()
    for t in range(int(a.max_s * 10)):
        pose, _ = poses(); new = np.stack([S[e].step(pose[e], rod[e]) for e in range(E)])
        for e in range(E):
            if S[e].done and fin[e] < 0: fin[e] = t
        if (fin >= 0).all() and t > fin.max() + 20: break
        for j in range(SUBS):
            for k in (0, 1):
                tip = world(rod[:, k] + (new[:, k] - rod[:, k]) * (j + 1) / SUBS); q = arms[k].data.joint_pos.torch; dq, ep, ew = ik(k, q, tip); dq = dq.clamp(-.03, .03)
                arms[k].set_joint_position_target_index(target=q + dq); arms[k].set_joint_velocity_target_index(target=dq * HZ * .9)
            s.write_data_to_sim(); sim.step(render=False); s.update(dt)
            if j % 2 == 1:
                rec.append(torch.cat([poses(True)] + [arms[k].data.body_link_pose_w.torch for k in (0, 1)], 1).clone())  # every env: the letters, then 7 links per arm
        track.append(float(ep.max())); rod = new
        for k in (0, 1):
            _, e_, w_ = ik(k, None, world(rod[:, k]))
            for e in np.flatnonzero((e_ > .02).cpu().numpy()):
                if (e, k) not in jam:
                    q_ = arms[k].data.joint_pos.torch[e].cpu().numpy(); jam[(e, k)] = t
                    print(f"JAM t={t/10} env{e} arm{k} err {1000*e_[e]:.0f}mm tilt {w_[e]:.2f} rod {np.round(rod[e], 3).tolist()} q {np.round(q_, 2).tolist()} other q {np.round(arms[1-k].data.joint_pos.torch[e].cpu().numpy(), 2).tolist()}", flush=True)
        if t % 100 == 99: print(f"t={t/10:.0f}s placed {[int(x.placed.sum()) for x in S]} rod error {1000*np.mean(track[-100:]):.1f} mm  {t/10/(time.time()-t0):.2f}x realtime", flush=True)
    R = [dict(env=e, spelled=bool(fin[e] >= 0), placed=int(S[e].placed.sum()), sim_s=float(fin[e] / 10), missing="".join(chars[i] for i in range(n) if not S[e].placed[i]), **S[e].stats) for e in range(E)]
    for r in R: print("RESULT", json.dumps(r))
    print(f"SPELLED {sum(r['spelled'] for r in R)}/{E} mean placed {np.mean([r['placed'] for r in R]):.1f}/{n}", flush=True)
    np.savez(a.out + ".npz", rec=torch.stack(rec).cpu().numpy().astype(np.float32), chars=chars, text=a.text.upper(), slots=slots, fps=60, origin=org.cpu().numpy(), links=arms[0].body_names, fin=fin)


cfg = sim_utils.SimulationCfg(dt=1 / HZ, device=a.device)
with launch_simulation(cfg, a): main(cfg)
