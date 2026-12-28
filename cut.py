"""Assemble the final video: rendered frames, captions, speed labels and the robot's own camera view.

    python cut.py edit.json out.mp4
edit.json: {"fps": 30, "clips": [{"frames": "renders/x", "captions": [[0, 3, "text"]], "start": 0, "len": 5, "speed": true, "cam": "runs/x", "env": 0}, {"card": ["line", ...], "len": 4}]}
"""
import io, json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import glyphs as G
from vision import CAMS, CAM_H, CAM_W, X0, project
E = json.load(open(sys.argv[1])); FPS, W, H = E.get("fps", 30), 1920, 1080
F = next(f for f in ("/usr/share/fonts/truetype/lato/Lato-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/System/Library/Fonts/Helvetica.ttc") if os.path.exists(f)); FL = F.replace("Lato-Bold", "Lato-Regular").replace("Sans-Bold", "Sans")
font = lambda s, light=False: ImageFont.truetype(FL if light else F, s)
fade = lambda t, a, b, d=.35: max(0., min(1., (t - a) / d, (b - t) / d))


def caption(im, text, k, sub=None):
    if k <= 0: return im
    o = Image.new("RGBA", im.size, (0, 0, 0, 0)); D = ImageDraw.Draw(o); f, g = font(46), font(30, True); y = H - 150 - (44 if sub else 0)
    for i in range(300): D.line([(0, H - 300 + i), (W, H - 300 + i)], fill=(5, 7, 12, int(190 * k * (i / 300) ** 1.3)))
    D.text((90, y), text, font=f, fill=(255, 255, 255, int(255 * k)))
    if sub: D.text((90, y + 62), sub, font=g, fill=(205, 212, 224, int(255 * k)))
    return Image.alpha_composite(im.convert("RGBA"), o).convert("RGB")


class Cam:
    """the left camera's picture with the letter finder's answers drawn on it"""
    def __init__(self, run, env):
        c = np.load(run + "_cam.npz"); self.data, self.end, self.E, self.every = c["data"], c["end"], int(c["envs"]), int(c["every"]); r = np.load(run + ".npz"); self.seen, self.chars, self.env = r["seen"][:, env], str(r["chars"]), env; self.f = font(17)
    def at(self, t):
        j = min(int(t * 10) // self.every, len(self.end) // self.E - 1); k = j * self.E + self.env; b = self.data[self.end[k - 1] if k else 0:self.end[k]]; im = Image.open(io.BytesIO(b.tobytes())).convert("RGB"); D = ImageDraw.Draw(im); S = 640 / CAM_W
        for ch, (u, v, a) in zip(self.chars, self.seen[min(j * self.every, len(self.seen) - 1)]):
            if abs(u) > 2: continue
            q = np.array([(sx * G.CELL_W * .58, sy * G.CELL_H * .56) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); c, s = math.cos(a), math.sin(a); q = q @ np.array([[c, s], [-s, c]]) + (u, v)
            p = project(*CAMS["cam_left"], np.c_[X0 - q[:, 1], q[:, 0], np.full(4, G.THICK)]) * S; D.polygon([tuple(x) for x in p], outline=(90, 255, 170), width=2); x, y = p[:, 0].min(), p[:, 1].min() - 20; D.rectangle([x, y, x + 18, y + 20], fill=(90, 255, 170)); D.text((x + 9, y + 10), ch, font=self.f, fill=(5, 30, 20), anchor="mm")
        return im


def frames():
    for c in E["clips"]:
        n = int(c["len"] * FPS)
        if "card" in c:
            for i in range(n):
                t = i / FPS; im = Image.new("RGB", (W, H), (10, 12, 18)); o = Image.new("RGBA", (W, H), (0, 0, 0, 0)); D = ImageDraw.Draw(o); y = H / 2 - 52 * len(c["card"])
                for k, line in enumerate(c["card"]): a = fade(t, .25 * k, c["len"]); D.text((W / 2, y + 104 * k), line, font=font(76 if k == 0 else 42, k > 0), fill=(255, 255, 255, int(255 * a)) if k == 0 else (190, 200, 215, int(255 * a)), anchor="mm")
                yield Image.alpha_composite(im.convert("RGBA"), o).convert("RGB")
            continue
        meta = json.load(open(c["frames"] + "/meta.json"))["frames"] if os.path.exists(c["frames"] + "/meta.json") else None; cam = Cam(c["cam"], c["env"]) if c.get("cam") else None; sf = c.get("src_fps", FPS); idx = lambda i: int((c.get("start", 0) + i / FPS) * sf)
        for i in range(n):
            t = i / FPS; im = Image.open(f"{c['frames']}/frames/{idx(i):05d}.png").convert("RGB")
            if im.size != (W, H): im = im.resize((W, H), Image.LANCZOS)
            if cam and c.get("cam_from", 0) <= t < c.get("cam_to", 1e9):
                v = cam.at(meta[idx(i)]["t"]); im.paste(Image.new("RGB", (648, 368), (235, 238, 245)), (W - 648 - 50, 50)); im.paste(v, (W - 644 - 50, 54)); D = ImageDraw.Draw(im); D.text((W - 644 - 50 + 12, 54 + 332), "What the robot sees", font=font(18), fill=(255, 255, 255))
            if c.get("speed") and meta and meta[idx(i)]["speed"] > 1.3: D = ImageDraw.Draw(im); D.text((90, 60), f"{meta[idx(i)]['speed']:.{0 if meta[idx(i)]['speed'] > 3 else 1}f}x speed", font=font(34), fill=(255, 255, 255))
            for q in c.get("captions", []): im = caption(im, q[2], fade(t, q[0], q[1]), q[3] if len(q) > 3 else None)
            k = min(1, (i + 1) / 8, (n - i) / 8) if c.get("dip", True) else 1
            yield im if k >= 1 else Image.eval(im, lambda x: int(x * k))


import shutil
ff = shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()
P = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", sys.argv[2]], stdin=subprocess.PIPE)
rng = np.random.default_rng(0); grain = [rng.normal(0, 1.3, (H, W, 1)).astype(np.float32) for _ in range(7)]    # a little grain hides colour banding on the dark table
for k, im in enumerate(frames()): P.stdin.write(np.clip(np.asarray(im, np.float32) + grain[k % 7] + .5, 0, 255).astype(np.uint8).tobytes())
P.stdin.close(); P.wait(); print("wrote", sys.argv[2])
