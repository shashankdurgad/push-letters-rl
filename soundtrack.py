"""Fit a generated 120 BPM song to the cut: loop whole phrases so its big moments land on the reveals, and open with a filter sweep.

    python soundtrack.py song.flac out.wav --play 0:8 0:56 --sweep 8 --hits 8 24 40 56
"""
import argparse
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
p = argparse.ArgumentParser(); p.add_argument("song"); p.add_argument("out"); p.add_argument("--play", nargs="+", required=True); p.add_argument("--sweep", type=float, default=0); p.add_argument("--hits", type=float, nargs="*", default=[]); p.add_argument("--len", type=float, default=61); a = p.parse_args()
y, sr = sf.read(a.song, always_2d=True); y = y / np.sqrt((y[8 * sr:40 * sr] ** 2).mean()) * .12; X = int(.012 * sr); out = np.zeros((0, y.shape[1]))
for part in a.play:                                                          # join parts on the bar line with a very short crossfade
    s, e = (int(float(v) * sr) for v in part.split(":")); q = y[max(s - (X if len(out) else 0), 0):e].copy()
    if len(out) and s < X: q = np.concatenate([np.zeros((X - s, y.shape[1])), q])
    if len(out): w = np.linspace(0, 1, X)[:, None]; out[-X:] = out[-X:] * (1 - w) + q[:X] * w; q = q[X:]
    out = np.concatenate([out, q])
if a.sweep:                                                                  # muffled at first, opening up until the sweep ends
    n, B = int(a.sweep * sr), 2048; z = None
    for i in range(0, n, B): f = 260 * (9000 / 260) ** ((i / n) ** 1.6); sos = butter(2, f, fs=sr, output="sos"); z = np.zeros((sos.shape[0], 2, y.shape[1])) if z is None else z; b = out[i:min(i + B, n)]; r, z = sosfilt(sos, b, axis=0, zi=z); out[i:i + len(b)] = r * (.75 + .25 * i / n)
N = int(a.len * sr); out = np.pad(out, ((0, max(0, N - len(out))), (0, 0)))[:N]; rng = np.random.default_rng(1)
for h in a.hits:                                                             # a rising breath of noise into each reveal, and a soft low thump on it
    n = int(1.4 * sr); t = np.linspace(0, 1, n); w = sosfilt(butter(2, [700, 7000], "band", fs=sr, output="sos"), rng.normal(size=(n, y.shape[1])), axis=0) * (t ** 3)[:, None] * .045; i = int(h * sr) - n; out[max(i, 0):i + n] += w[max(-i, 0):]
    n = int(1.1 * sr); t = np.arange(n) / sr; b = np.sin(2 * np.pi * (42 * t + 34 * .06 * (1 - np.exp(-t / .06)))) * np.exp(-t / .30) * .26; i = int(h * sr); m = min(n, N - i); out[i:i + m] += b[:m, None]
out = np.tanh(out * 1.15) / 1.15; sf.write(a.out, out, sr, subtype="PCM_24"); print(a.out, len(out) / sr, "peak", abs(out).max())
