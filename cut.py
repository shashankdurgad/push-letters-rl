"""Assemble the video: rendered frames, titles, the training counter, the robot's own camera view, a light grade, and sound.

    python cut.py edit.json out.mp4 [--music song.flac --offset 0.0] [--still 12.5 ...]
"""
import argparse, io, json, math, os, shutil, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import glyphs as G
from vision import CAMS, CAM_H, CAM_W, X0, project
p = argparse.ArgumentParser(); p.add_argument("edit"); p.add_argument("out"); p.add_argument("--music"); p.add_argument("--offset", type=float, default=0, help="where in the song the video starts"); p.add_argument("--still", type=float, nargs="*"); a = p.parse_args()
E = json.load(open(a.edit)); FPS, W, H = E.get("fps", 30), 1920, 1080; BLUE, MINT, WHITE, SOFT = (56, 160, 255), (64, 224, 150), (255, 255, 255), (196, 208, 226)
FONT = next((f for f in (os.path.expanduser("~/.fonts/Inter.ttf"), "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf") if os.path.exists(f))); cache = {}


def font(size, weight=700):
    if (size, weight) not in cache:
        f = ImageFont.truetype(FONT, size)
        try: f.set_variation_by_axes([min(32, max(14, size)), weight])
        except OSError: pass
        cache[size, weight] = f
    return cache[size, weight]
out3 = lambda x: 1 - (1 - min(max(x, 0), 1)) ** 3
fade = lambda t, a, b, d=.4: max(0., min(1., (t - a) / d, (b - t) / .25))
rgba = lambda c, k: (*c, int(255 * max(0, min(1, k))))


class Layer:
    """everything drawn on top of one frame"""
    def __init__(self): self.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); self.D = ImageDraw.Draw(self.im); self.shade = None
    def text(self, xy, s, f, c, k, anchor="ls", track=0):
        if not track: self.D.text(xy, s, font=f, fill=rgba(c, k), anchor=anchor); return
        x, y = xy
        for ch in s: self.D.text((x, y), ch, font=f, fill=rgba(c, k), anchor="ls"); x += f.getlength(ch) + track
    def pill(self, box, c, k, r=None): self.D.rounded_rectangle(box, radius=r or (box[3] - box[1]) / 2, fill=rgba(c, k))


YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); LOW = np.clip((YY / H - .52) / .48, 0, 1)[..., None] ** 1.2; VIG = 1 - .22 * np.clip(((XX / W - .5) ** 2 * 1.5 + (YY / H - .5) ** 2 * 1.7) * 1.5, 0, 1)[..., None]; CARD = np.clip(1.2 - np.hypot((XX / W - .5) * 1.1, YY / H - .5), 0, 1)[..., None]
def grade(im):
    """bloom around the lights, a little contrast, darker corners"""
    x = np.asarray(im, np.float32) / 255; x = x * 1.38 / (1 + .38 * x); s = np.asarray(im.resize((W // 4, H // 4), Image.BOX), np.float32) / 255; m = s.max(-1, keepdims=True); hot = Image.fromarray((np.clip(s * np.clip((m - .55) / .4, 0, 1), 0, 1) * 255).astype(np.uint8)); glow = 0
    for r, k in ((4, .30), (14, .26), (40, .22)): glow = glow + k * np.asarray(hot.filter(ImageFilter.GaussianBlur(r)).resize((W, H), Image.BILINEAR), np.float32) / 255
    x = 1 - (1 - x) * (1 - np.clip(glow, 0, 1)); x = np.clip(x, 0, 1); x = x * (1 - .16) + .16 * x * x * (3 - 2 * x); return x * VIG


def title(L, q, t):
    """[from, to, headline, line below, small label above]"""
    k = fade(t, q[0], q[1]); e = out3((t - q[0]) / .55); y = H - 118 - (58 if len(q) > 3 and q[3] else 0)
    if k <= 0: return 0
    f = font(q[5] if len(q) > 5 else 84, 750); L.text((96, y + 26 * (1 - e)), q[2], f, WHITE, k, track=-1.5)
    if len(q) > 3 and q[3]: k2 = fade(t, q[0] + .18, q[1]); L.text((99, y + 66 + 18 * (1 - out3((t - q[0] - .18) / .55))), q[3], font(41, 480), SOFT, k2)
    if len(q) > 4 and q[4]: L.text((99, y - 104 + 10 * (1 - e)), q[4].upper(), font(29, 700), BLUE, k, track=4)
    L.D.rectangle([96, H - 74, 96 + 150 * e, H - 69], fill=rgba(BLUE, k)); return k


def counter(L, c, t, meta, i):
    """hours trained and success rate, sliding from one training stage to the next"""
    S, f = c["stages"], meta[i]; n = f["stage"]; first = next(j for j in range(len(meta)) if meta[j]["stage"] == n); u = out3((i - first) / FPS / .9); A = S[max(n - 1, 0)]; B = S[n]; mix = lambda k: A[k] + (B[k] - A[k]) * u; k = fade(t, .2, c["len"] - .05); h, s = mix("hours"), mix("placed")
    x, y = 96, H - 262; L.pill([56, y - 146, 1000, y + 176], (5, 9, 17), .74 * k, 30); L.text((x, y - 92), "HOURS OF TRAINING", font(29, 700), BLUE, k, track=4); L.text((x - 4, y + 34), f"{h:.1f}", font(132, 800), WHITE, k, track=-4)
    x2 = 580; L.text((x2, y - 92), "LETTERS PLACED", font(29, 700), MINT, k, track=4); L.text((x2 - 4, y + 34), f"{100*s:.0f}%", font(132, 800), WHITE, k, track=-4)
    L.pill([x, y + 74, x + 860, y + 86], (255, 255, 255), .16 * k); L.pill([x, y + 74, x + max(12, 860 * s), y + 86], MINT, k); L.text((x, y + 136), B["note"], font(41, 480), SOFT, k * min(1, (i - first) / 8)); return k


class Cam:
    """the left camera's picture with the letter finder's answers drawn on it"""
    def __init__(self, run, env):
        c = np.load(run + "_cam.npz"); self.data, self.end, self.E, self.every = c["data"], c["end"], int(c["envs"]), int(c["every"]); r = np.load(run + ".npz"); self.seen, self.chars, self.env = r["seen"][:, env], str(r["chars"]), env
    def at(self, t):
        j = min(int(t * 10) // self.every, len(self.end) // self.E - 1); k = j * self.E + self.env; b = self.data[self.end[k - 1] if k else 0:self.end[k]]; im = Image.open(io.BytesIO(b.tobytes())).convert("RGB"); im = Image.eval(im, lambda v: int(v * .62)); D = ImageDraw.Draw(im); S = im.width / CAM_W
        for ch, (u, v, an) in zip(self.chars, self.seen[min(j * self.every, len(self.seen) - 1)]):
            if abs(u) > 2: continue
            q = np.array([(sx * G.CELL_W * .58, sy * G.CELL_H * .56) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); c, s = math.cos(an), math.sin(an); q = q @ np.array([[c, s], [-s, c]]) + (u, v)
            z = project(*CAMS["cam_left"], np.c_[X0 - q[:, 1], q[:, 0], np.full(4, G.THICK)]) * S; D.polygon([tuple(x) for x in z], outline=MINT, width=2); x, y = z[:, 0].min(), z[:, 1].min() - 21; D.rounded_rectangle([x, y, x + 19, y + 20], 4, fill=MINT); D.text((x + 9.5, y + 10), ch, font=font(16, 800), fill=(4, 28, 18), anchor="mm")
        return im


def inset(L, cam, t, k):
    v = cam.at(t).resize((608, 342), Image.LANCZOS); x, y = W - 608 - 64, 64; m = Image.new("L", v.size, 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, 607, 341], 20, fill=int(255 * k)); L.D.rounded_rectangle([x - 3, y - 3, x + 610, y + 344], 23, fill=rgba(BLUE, .9 * k)); L.im.paste(Image.composite(v, Image.new("RGB", v.size, BLUE), m.point(lambda q: 255 if q else 0)).convert("RGBA"), (x, y), m)
    L.pill([x + 16, y + 292, x + 262, y + 328], (6, 10, 18), .8 * k); L.text((x + 139, y + 310), "WHAT THE ROBOT SEES", font(17, 700), WHITE, k, anchor="mm")


def card(L, c, t):
    k = lambda d: fade(t, d, 1e9, .5); r = lambda d: 22 * (1 - out3((t - d) / .6)); cx = W / 2
    L.text((cx, 330 + r(.1)), "TRAINED LOCALLY ON", font(34, 700), BLUE, k(.1), "mm"); L.text((cx, 425 + r(.2)), c["card"], font(104, 800), WHITE, k(.2), "mm")
    n = len(c["stats"])
    for j, (big, small) in enumerate(c["stats"]): x = cx + (j - (n - 1) / 2) * 470; d = .45 + .12 * j; L.text((x, 600 + r(d)), big, font(80, 800), MINT, k(d), "mm"); L.text((x, 664 + r(d)), small, font(33, 480), SOFT, k(d), "mm")
    L.text((cx, 800 + r(.95)), c["link"], font(40, 600), WHITE, k(.95), "mm"); L.text((cx, 1000), c["small"], font(26, 480), SOFT, .8 * k(1.1), "mm")


def frames(only=None):
    base = 0
    for c in E["clips"]:
        n = round(c["len"] * FPS); want = [i for i in range(n) if only is None or base + i in only]; meta = json.load(open(c["frames"] + "/meta.json"))["frames"]; cam = Cam(c["cam"], c["env"]) if c.get("cam") and want else None; s0 = round(c.get("start", 0) * FPS)
        for i in want:
            t = i / FPS; x = grade(Image.open(f"{c['frames']}/frames/{s0 + i:05d}.png").convert("RGB")); L = Layer(); dark = 0
            if cam: inset(L, cam, meta[s0 + i]["t"], fade(t, c.get("cam_from", .2), c["len"]))
            if c.get("speed") and meta[s0 + i]["speed"] > 1.3: v = meta[s0 + i]["speed"]; s = f"{v:.0f}× speed" if v > 3 else f"{v:.1f}× speed"; L.pill([64, 58, 64 + font(30, 700).getlength(s) + 48, 112], (6, 10, 18), .72); L.text((88, 85), s, font(30, 700), WHITE, 1, "lm")
            if "stages" in c: dark = max(dark, counter(L, c, t, meta, s0 + i))
            for q in c.get("titles", []): dark = max(dark, title(L, q, t))
            if c.get("tag"): L.text((W - 64, H - 48), "Trained on 2 × Dell Pro Max with GB10", font(26, 600), WHITE, .75, "rs")
            if dark: x = x * (1 - .72 * dark * LOW)
            if "card" in c: x = x * (1 - out3(t / .6) * (.62 + .22 * CARD)); card(L, c, t)
            o = np.asarray(L.im, np.float32) / 255; x = x * (1 - o[..., 3:]) + o[..., :3] * o[..., 3:]
            hit = max([math.exp(-(t - h) / .16) for h in c.get("hits", []) if t >= h] or [0]); x = x + (1 - x) * .34 * hit * np.array([.75, .88, 1.], np.float32)      # a short flash on the beat
            g = base + i; x = x * min(1, (g + 1) / 6) if E.get("fade_in") else x; left = TOTAL - g; x = x * min(1, left / 15); yield x
        base += n


TOTAL = sum(round(c["len"] * FPS) for c in E["clips"])
if a.still is not None:
    for s, x in zip(sorted(a.still), frames({round(s * FPS) for s in a.still})): Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8)).save(f"{a.out}_{s:05.1f}.jpg", quality=92)
    raise SystemExit
ff = shutil.which("ffmpeg"); D = TOTAL / FPS; sound = ["-ss", str(a.offset), "-i", a.music, "-af", f"afade=t=in:d=0.05,afade=t=out:st={D-1.2}:d=1.2,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000", "-c:a", "aac", "-b:a", "256k", "-t", str(D)] if a.music else []
P = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", *sound, "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
rng = np.random.default_rng(0); grain = [rng.normal(0, 1.1, (H, W, 1)).astype(np.float32) for _ in range(7)]    # a little grain hides colour banding in the dark
for k, x in enumerate(frames()): P.stdin.write(np.clip(x * 255 + grain[k % 7] + .5, 0, 255).astype(np.uint8).tobytes())
P.stdin.close(); assert P.wait() == 0; print("wrote", a.out)
