"""The Isaac Sim table: two UR5e arms with push-rods, letter blocks, two cameras. Import only after the launcher args are parsed.

World frame: table top z = 0, arm bases at x = 0, reader sits at +x looking back at the arms.
Reader frame (used by the planner and policy): u = right = world y, v = up = X0 - world x.
"""
import math, os
import numpy as np, torch
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass, instantiate, replace
from isaaclab.utils.math import create_rotation_matrix_from_view, matrix_from_quat, quat_from_matrix
import glyphs as G
from core import PH, Z_UP
from robots import UR5E_CFG
from speller import HOME
from vision import CAMS, CAM_H, CAM_W, FOCAL, APERTURE

ROD, X0, BASE_Y, HZ = 0.24, 0.42, 0.32, 120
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
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1400.0))
    sun = AssetBaseCfg(prim_path="/World/sun", spawn=sim_utils.DistantLightCfg(intensity=900.0, angle=8.0), init_state=AssetBaseCfg.InitialStateCfg(rot=(0.25, 0.2, 0.0, 0.947)))
    table = static("Table", sim_utils.CuboidCfg, (0.42, 0, -0.03), (.085, .092, .105), size=(1.15, 1.7, 0.06))


def camera(name, eye, look):
    from isaaclab.sensors import CameraCfg
    R = create_rotation_matrix_from_view(torch.tensor([eye]), torch.tensor([look]), up_axis="Z", device="cpu")
    return CameraCfg(prim_path="{ENV_REGEX_NS}/" + name, update_period=0.0, height=CAM_H, width=CAM_W, data_types=["rgb"],
                     spawn=sim_utils.PinholeCameraCfg(focal_length=FOCAL, horizontal_aperture=APERTURE, clipping_range=(0.05, 10)),
                     offset=CameraCfg.OffsetCfg(pos=eye, rot=tuple(quat_from_matrix(R)[0].tolist()), convention="opengl"))


class Table:
    """n blocks and two arms, in E parallel worlds"""
    def __init__(self, cfg, chars, E, cameras=False, spacing=4.0):
        self.chars, self.n, self.E, D = chars, len(chars), E, cfg.device; self.D = D
        c = SceneCfg(num_envs=E, env_spacing=spacing, replicate_physics=True); usd = {ch: letter_usd(ch) for ch in set(chars)}
        for k in (0, 1):
            setattr(c, f"arm{k}", replace(UR5E_CFG, prim_path="{ENV_REGEX_NS}/Arm%d" % k, init_state=replace(UR5E_CFG.init_state, pos=(0, (2 * k - 1) * BASE_Y, 0))))
            # push-rod and its holder are extra shapes on the last wrist link
            for nm, r, h, z, col in (("rod", G.PUSHER_R, 0.12, ROD - 0.06, (.85, .85, .87)), ("holder", 0.026, 0.115, 0.0625, (.08, .08, .09))):
                setattr(c, f"{nm}{k}", AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Arm%d/wrist_3_link/%s" % (k, nm), init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, z)),
                        spawn=sim_utils.CylinderCfg(radius=r, height=h, axis="Z", collision_props=sim_utils.CollisionPropertiesCfg(), visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=col, metallic=.6, roughness=.3),
                        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=.4, dynamic_friction=.4))))
        for i, ch in enumerate(chars):
            setattr(c, f"L{i}", RigidObjectCfg(prim_path="{ENV_REGEX_NS}/L%d" % i, spawn=sim_utils.UsdFileCfg(usd_path=usd[ch], rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, max_depenetration_velocity=0.5)),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.1 + .1 * (i % 7), -.5 + .1 * (i // 7), G.THICK / 2))))
        if cameras:
            for nm, (eye, look) in CAMS.items(): setattr(c, nm, camera(nm, eye, look))
        self.cams = list(CAMS) if cameras else []
        self.sim = sim_utils.SimulationContext(cfg); self.s = s = instantiate(c); self.sim.reset(); s.reset(); self.dt = 1 / HZ
        self.arms = [s["arm0"], s["arm1"]]; self.org = s.env_origins; self.b = self.arms[0].body_names.index("wrist_3_link"); self.jb = self.b - 1 if self.arms[0].is_fixed_base else self.b
        self.zero6 = torch.zeros(E, 6, device=D); self.Rt = torch.tensor([[0., -1, 0], [-1, 0, 0], [0, 0, -1]], device=D)
        q0 = torch.tensor([[-.3, -1.7, 2.0, -1.87, -1.57, 0.], [math.pi + .3, -1.44, -2.0, 1.87, 1.57, 0.]], device=D)      # mirror-image poses: both elbows lean outward
        self.qd = [q0[k].expand(E, 6).clone() for k in (0, 1)]

    def place(self, P):
        """P (E,n,3) block poses in the reader frame; a NaN parks the block out of sight"""
        for i in range(self.n):
            p = torch.tensor(np.nan_to_num(P[:, i], nan=0.0), dtype=torch.float, device=self.D); L = self.s[f"L{i}"]; ps = L.data.default_root_pose.torch.clone(); q = ps[:, 3:7] * 0
            hide = torch.tensor(np.isnan(P[:, i, 0]), device=self.D)
            qi = 3 if L.data.default_root_pose.torch[0, 6] > .5 else 0       # quaternion order used by this Isaac Lab (xyzw or wxyz)
            yw = p[:, 2] + math.pi / 2; ps[:, 0], ps[:, 1], ps[:, 2] = X0 - p[:, 1], p[:, 0], G.THICK / 2
            ps[hide, 0], ps[hide, 1], ps[hide, 2] = -1.2 - .1 * (i % 5), -.3 + .1 * (i // 5), -1.0; ps[:, :3] += self.org
            q[:, qi] = torch.cos(yw / 2); q[:, 2 if qi == 3 else 3] = torch.sin(yw / 2); ps[:, 3:7] = q
            L.write_root_pose_to_sim_index(root_pose=ps); L.write_root_velocity_to_sim_index(root_velocity=self.zero6)

    def ik(self, k, tip):
        """one damped least squares step from the arm's measured pose to the wanted rod-tip centre"""
        A_ = self.arms[k].data; P_ = A_.body_link_pose_w.torch[:, self.b]; R = matrix_from_quat(P_[:, 3:7]); J = A_.body_link_jacobian_w.torch[:, self.jb][:, :, :6]; E, D = self.E, self.D
        ep = tip + torch.tensor([0, 0, ROD - PH], device=D) - (P_[:, :3] - self.org)
        ew = .5 * sum(torch.linalg.cross(R[:, :, m], self.Rt[:, m].expand(E, 3), dim=-1) for m in range(3))
        A = J @ J.transpose(1, 2) + 1e-5 * torch.eye(6, device=D)
        return (J.transpose(1, 2) @ torch.linalg.solve(A, torch.cat([ep, ew], -1)[..., None]))[..., 0], ep.norm(dim=-1), ew.norm(dim=-1)

    def world(self, r):
        return torch.tensor(np.stack([X0 - r[..., 1], r[..., 0], r[..., 2]], -1), dtype=torch.float, device=self.D)

    def step(self, render=False):
        self.s.write_data_to_sim(); self.sim.step(render=render); self.s.update(self.dt)

    def settle(self, rod, iters=250, k_=(0, 1)):
        """jump both arms to rods (E,2,3); returns the worst error in metres"""
        for _ in range(iters):
            for k in k_:
                self.arms[k].write_joint_position_to_sim_index(position=self.qd[k]); self.arms[k].write_joint_velocity_to_sim_index(velocity=self.zero6); self.arms[k].set_joint_position_target_index(target=self.qd[k])
            self.step(); err = []
            for k in k_:
                dq, ep, _ = self.ik(k, self.world(rod[:, k])); self.qd[k] = self.qd[k] + dq.clamp(-.1, .1); err.append(ep)
        return torch.stack(err, 1)

    def poses(self):
        """blocks: (E,n,3) numpy reader-frame poses, and (E,n,7) raw world poses"""
        E, n = self.E, self.n; X = torch.stack([self.s[f"L{i}"].data.root_link_pose_w.torch for i in range(n)], 1)
        R = matrix_from_quat(X[..., 3:7].reshape(-1, 4)).view(E, n, 3, 3); x = X[..., :3] - self.org[:, None]
        yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0]) - math.pi / 2
        return torch.stack([x[..., 1], X0 - x[..., 0], (yaw + math.pi) % (2 * math.pi) - math.pi], -1).cpu().numpy(), X

    def images(self):
        """(E,cams,3,H,W) uint8"""
        out = []
        for c in self.cams:
            x = self.s[c].data.output["rgb"]; x = x.torch if hasattr(x, "torch") else x; out.append(x[..., :3].permute(0, 3, 1, 2))
        return torch.stack(out, 1).to(torch.uint8)
