"""Top-down contact sheet or mp4 of a desk_sim trace."""
import sys, math, numpy as np
from PIL import Image, ImageDraw
import glyphs as G
f, out = sys.argv[1], sys.argv[2]; d = np.load(f); tr, n, chars, slots = d["tr"], int(d["n"]), str(d["chars"]), d["slots"]
S, W, H = 560, 760, 370
px = lambda u, v: ((u + .68) * S, (0.23 - v) * S)
def poly(c, x, y, a):
    for cx, cy, hx, hy, b in G.boxes(c):
        P = []
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            lx, ly = cx + math.cos(b) * sx * hx - math.sin(b) * sy * hy, cy + math.sin(b) * sx * hx + math.cos(b) * sy * hy
            P.append(px(x + math.cos(a) * lx - math.sin(a) * ly, y + math.sin(a) * lx + math.cos(a) * ly))
        yield P
def frame(t):
    im = Image.new("RGB", (W, H), "#20242c"); D = ImageDraw.Draw(im); p, r = tr[t][:3 * n].reshape(n, 3), tr[t][3 * n:].reshape(2, 3)
    for s in slots: D.rectangle([*px(s[0] - .025, s[1] + .035), *px(s[0] + .025, s[1] - .035)], outline="#4b5563")
    for k, c in enumerate(chars):
        ok = min(np.hypot(*(p[k, :2] - s)) for s, q in zip(slots, chars) if q == c) < .0085
        for P in poly(c, *p[k]): D.polygon(P, fill="#45b06a" if ok else "#d8c9a5")
    for a in (0, 1):
        x, y = px(*r[a, :2]); R = 5 if r[a, 2] < .045 else 8; D.ellipse([x - R, y - R, x + R, y + R], fill=("#ef5350", "#42a5f5")[a] if r[a, 2] < .045 else None, outline=("#ef5350", "#42a5f5")[a], width=2)
    D.text((8, 6), f"t = {t/10:.1f} s", fill="white"); return im
if out.endswith(".mp4"):
    import imageio.v2 as iio
    iio.mimwrite(out, [np.array(frame(t)) for t in range(0, len(tr), 4)], fps=20, macro_block_size=2)
else:
    I = np.linspace(0, len(tr) - 1, 12).astype(int); sh = Image.new("RGB", (W * 3, H * 4))
    for k, t in enumerate(I): sh.paste(frame(t), (W * (k % 3), H * (k // 3)))
    sh.resize((W * 3 * 2 // 3, H * 4 * 2 // 3)).save(out)
