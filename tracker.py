"""From two camera pictures to one steady pose per block.

The finder names what it sees; this keeps identities (which of the three P's is which), rides out moments when an arm
hides a block, and resolves the 180-degree twins (H, I, N, O, S, X, Z) by continuity.
"""
import numpy as np, torch
from scipy.optimize import linear_sum_assignment
import glyphs as G
from vision import FOLD, LetterNet, decode, rectify, warp_grid

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


class Eyes:
    def __init__(self, ckpt, chars, E, device="cuda", blend=0.7):
        self.net = LetterNet().to(device).eval(); self.net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)); self.grid = warp_grid(device)
        self.lid = np.array([G.LETTERS.index(c) for c in chars]); self.pose = np.full((E, len(chars), 3), np.nan); self.blend, self.device = blend, device; self.hidden = np.zeros((E, len(chars)), int); self.raw = None

    @torch.no_grad()
    def find(self, img):
        with torch.autocast("cuda", torch.bfloat16): o = self.net(rectify(img.to(self.device), self.grid))
        return decode(o, thr=.25)

    def look(self, img, rod=None):
        """img (E,2,3,H,W) uint8 -> (E,n,3) block poses in the reader frame"""
        self.raw = self.find(img)
        for e, r in enumerate(self.raw):
            P = self.pose[e]; new = np.isnan(P[:, 0])
            for c in set(self.lid):
                I, J = np.flatnonzero(self.lid == c), np.flatnonzero(r[:, 0] == c)
                if len(J) > len(I) and new[I].any(): J = J[np.argsort(-r[J, 4])[:len(I)]]
                if not len(J): self.hidden[e, I] += 1; continue
                D = np.where(new[I][:, None], .5, np.linalg.norm(np.nan_to_num(P[I])[:, None, :2] - r[J][None, :, 1:3], axis=-1)); a, b = linear_sum_assignment(D); hit = set()
                for x, y in zip(a, b):
                    i, q = I[x], r[J[y], 1:4]
                    if not new[i] and D[x, y] > .03 + .01 * self.hidden[e, i]: continue                    # too far to be the same block, unless it has been lost for a while
                    hit.add(i); f = int(FOLD[c])
                    if new[i]: P[i] = q; continue
                    d = q[2] - P[i, 2]; d = wrap(d * f) / f; w = self.blend; P[i, :2] += w * (q[:2] - P[i, :2]); P[i, 2] = wrap(P[i, 2] + w * d)
                for i in I: self.hidden[e, i] = 0 if i in hit else self.hidden[e, i] + 1
            miss = np.isnan(P[:, 0])
            if miss.any() and self.hidden[e].max() > 20: raise RuntimeError("cannot find on the table: " + " ".join(G.LETTERS[k] for k in self.lid[miss]))
        out = self.pose.copy(); out[np.isnan(out)] = 9.0                  # not seen yet: treat as far away
        return out
