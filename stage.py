"""Building blocks for the path-traced scenes. Import after SimulationApp has started; call new_stage() first."""
import math
import numpy as np, shapely
import carb, omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
from shapely.geometry import Polygon
from shapely.ops import unary_union
import glyphs as G
stage = None


def new_stage():
    global stage
    omni.usd.get_context().new_stage(); stage = omni.usd.get_context().get_stage(); UsdGeom.SetStageUpAxis(stage, "Z"); UsdGeom.SetStageMetersPerUnit(stage, 1)
    carb.settings.get_settings().set_bool("/app/player/playSimulations", False); return stage


def quality(spp):
    S = carb.settings.get_settings()
    for key in ("/app/viewport/grid/enabled", "/persistent/app/viewport/grid/enabled", "/app/viewport/show/axis", "/persistent/app/viewport/displayOptions"): S.set(key, 0 if key.endswith("Options") else False)
    for key, v in (("/rtx/rendermode", "PathTracing"), ("/rtx/pathtracing/spp", spp), ("/rtx/pathtracing/totalSpp", spp), ("/rtx/pathtracing/optixDenoiser/enabled", True), ("/rtx/pathtracing/maxBounces", 6), ("/rtx/post/tonemap/op", 6), ("/rtx/post/histogram/enabled", False), ("/rtx/post/tonemap/filmIso", 100.)): S.set(key, v)


def material(name, color, rough=.5, metal=0., coat=0., emit=None):
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}"); s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/S"); s.CreateIdAttr("UsdPreviewSurface"); F = Sdf.ValueTypeNames
    s.CreateInput("diffuseColor", F.Color3f).Set(Gf.Vec3f(*color)); s.CreateInput("roughness", F.Float).Set(rough); s.CreateInput("metallic", F.Float).Set(metal); s.CreateInput("clearcoat", F.Float).Set(coat)
    if emit: s.CreateInput("emissiveColor", F.Color3f).Set(Gf.Vec3f(*emit))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface"); return m
bind = lambda pr, m: UsdShade.MaterialBindingAPI.Apply(pr.GetPrim()).Bind(m)


def mesh(path, V, Fc, mat):
    m = UsdGeom.Mesh.Define(stage, path); m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v)) for v in V])); m.CreateFaceVertexCountsAttr([len(f) for f in Fc])
    m.CreateFaceVertexIndicesAttr([int(i) for f in Fc for i in f]); m.CreateSubdivisionSchemeAttr("none"); m.CreateDoubleSidedAttr(True); bind(m, mat); return m


def letter_mesh(path, ch, mat, bevel=0.0016, r=0.0022):
    """the union of the collision boxes, with softened corners and a bevelled edge"""
    P = []
    for x, y, hx, hy, w in G.boxes(ch):
        c, s = math.cos(w), math.sin(w); P.append(Polygon([(x + c * i * hx - s * j * hy, y + s * i * hx + c * j * hy) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).buffer(1e-5))
    poly = unary_union(P).buffer(-r, quad_segs=5).buffer(2 * r, quad_segs=5).buffer(-r, quad_segs=5); poly = poly if poly.geom_type == "Polygon" else max(poly.geoms, key=lambda g: g.area)
    poly = shapely.geometry.polygon.orient(poly); V, Fc, h = [], [], G.THICK / 2; ins = []
    for ring in [poly.exterior, *poly.interiors]:
        q = np.array(ring.coords)[:-1]; keep = np.linalg.norm(q - np.roll(q, 1, 0), axis=1) > 1e-5; q = q[keep]; t1, t2 = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q
        nn = lambda t: np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1)[:, None]; nm = nn(t1) + nn(t2); nm /= np.linalg.norm(nm, axis=1)[:, None]; qi = q - bevel * nm; ins.append(qi); k, m0 = len(q), len(V)
        for z, ring_ in ((-h, qi), (-h + bevel, q), (h - bevel, q), (h, qi)): V += [(*u, z) for u in ring_]
        for L in range(3): Fc += [[m0 + L * k + i, m0 + L * k + (i + 1) % k, m0 + (L + 1) * k + (i + 1) % k, m0 + (L + 1) * k + i] for i in range(k)]
    for tri in shapely.constrained_delaunay_triangles(Polygon(ins[0], ins[1:])).geoms:
        c = list(tri.exterior.coords)[:3]
        if not tri.exterior.is_ccw: c = c[::-1]
        for z, o in ((h, c), (-h, c[::-1])): m0 = len(V); V += [(*u, z) for u in o]; Fc.append([m0, m0 + 1, m0 + 2])
    return mesh(path, V, Fc, mat)


def prim_box(path, c, s, mat):
    b = UsdGeom.Cube.Define(stage, path); b.CreateSizeAttr(1.); x = UsdGeom.Xformable(b); x.AddTranslateOp().Set(Gf.Vec3d(*c)); x.AddScaleOp().Set(Gf.Vec3f(*s)); bind(b, mat); return b


def light(path, pos, look, w, h, inten, col):
    L = UsdLux.RectLight.Define(stage, path); L.CreateWidthAttr(w); L.CreateHeightAttr(h); L.CreateIntensityAttr(inten); L.CreateColorAttr(Gf.Vec3f(*col)); UsdGeom.Xformable(L).AddTransformOp().Set(cam_matrix(pos, look))
def cam_matrix(eye, tgt):
    e, t = Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, tgt)); up = Gf.Vec3d(0, 0, 1) if abs((t - e).GetNormalized()[2]) < .995 else Gf.Vec3d(-1, 0, 0)
    return Gf.Matrix4d().SetLookAt(e, t, up).GetInverse()


def ops(pr):
    x = UsdGeom.Xformable(pr); x.ClearXformOpOrder(); x.SetResetXformStack(True); return x.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "replay"), x.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, "replay")


def film(app, grab, frames, pose, view, save, far):
    """Render a list of frames. The renderer works a few frames behind, and by different amounts for objects and camera, so measure both delays first and match them."""
    small = lambda: grab()[::4, ::4].astype(np.float32); diff = lambda a, b: np.abs(a - b).mean()
    def settle():
        old = small()
        for _ in range(60):
            for _ in range(8): app.update()
            new = small()
            if diff(old, new) < .02: return new
            old = new
        raise RuntimeError("the picture never settled")
    def delay(put):                                                          # the update at which the picture first matches the new, settled one
        put(frames[0]); a = settle(); put(far); b = settle(); assert diff(a, b) > .3, "test frames look the same"; put(frames[0]); settle(); put(far)
        for q in range(1, 25):
            app.update()
            if diff(small(), b) < .1 * diff(a, b): return q
        raise RuntimeError("the picture never changed")
    n = len(frames); pose(frames[0]); view(frames[0]); P = delay(pose); C = delay(view); print(f"DELAY objects {P} camera {C}", flush=True); assert P >= C
    for m in range(n + P - 1):
        pose(frames[min(m, n - 1)]); view(frames[min(max(m - (P - C), 0), n - 1)]); app.update()
        if m >= P - 1: save(frames[m - (P - 1)], grab())
