"""Chunky block letters as unions of boxes (metres). Glyph frame: x right, y up, origin at the 50x70 mm cell centre."""
import math
import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CELL_W, CELL_H, THICK = 0.050, 0.070, 0.025
PITCH, ROW_PITCH = 0.080, 0.130
PUSHER_R = 0.007
NBOX = 6
DENSITY = 600.0
SYMMETRIC = set("HINOSXZ")         # look the same turned by 180 degrees

# (cx, cy, half_x, half_y, yaw_deg) in mm
_B = {
    "A": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 28, 11, 7, 0), (0, -4, 11, 7, 0)],
    "B": [(-18, 0, 7, 35, 0), (3, 28, 14, 7, 0), (3, 0, 14, 7, 0), (3, -28, 14, 7, 0), (18, 14, 7, 9, 0), (18, -14, 7, 9, 0)],
    "C": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (7, -28, 18, 7, 0)],
    "D": [(-18, 0, 7, 35, 0), (-2, 28, 9, 7, 0), (-2, -28, 9, 7, 0), (18, 0, 7, 19, 0), (11.5, 22, 11, 6.5, -45), (11.5, -22, 11, 6.5, 45)],
    "E": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (4, 0, 15, 7, 0), (7, -28, 18, 7, 0)],
    "F": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (4, -2, 15, 7, 0)],
    "G": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (7, -28, 18, 7, 0), (18, -15, 7, 20, 0), (10, -2, 9, 6.5, 0)],
    "H": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 0, 11, 7, 0)],
    "I": [(0, 0, 7, 35, 0)],
    "J": [(18, 0, 7, 35, 0), (-7, -28, 18, 7, 0), (-18, -14, 7, 8, 0)],
    "K": [(-18, 0, 7, 35, 0), (5, 16, 6.5, 20, -41), (5, -16, 6.5, 20, 41)],
    "L": [(-18, 0, 7, 35, 0), (7, -28, 18, 7, 0)],
    "M": [(-20, 0, 5, 35, 0), (20, 0, 5, 35, 0), (-8.5, 14, 5, 18, 28), (8.5, 14, 5, 18, -28)],
    "N": [(-19, 0, 6, 35, 0), (19, 0, 6, 35, 0), (0, 0, 6, 31, 27)],
    "O": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 28, 11, 7, 0), (0, -28, 11, 7, 0)],
    "P": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (7, -3, 18, 7, 0), (18, 12.5, 7, 8.5, 0)],
    "Q": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 28, 11, 7, 0), (0, -28, 11, 7, 0), (13, -23, 5.5, 14, 45)],
    "R": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (7, -1, 18, 7, 0), (18, 13.5, 7, 7.5, 0), (9, -20, 6.5, 14, 30)],
    "S": [(0, 28, 25, 7, 0), (0, 0, 25, 7, 0), (0, -28, 25, 7, 0), (-18, 14, 7, 7, 0), (18, -14, 7, 7, 0)],
    "T": [(0, 28, 25, 7, 0), (0, -7, 7, 28, 0)],
    "U": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, -28, 11, 7, 0)],
    "V": [(-9.5, 1, 6.5, 32.5, 16), (9.5, 1, 6.5, 32.5, -16)],
    "W": [(-16.5, 0, 5, 34, 7), (-5.5, -9, 5, 24, -13), (5.5, -9, 5, 24, 13), (16.5, 0, 5, 34, -7)],
    "X": [(0, 0, 6.5, 36, 29), (0, 0, 6.5, 36, -29)],
    "Y": [(0, -16, 7, 19, 0), (-10.5, 16.5, 6.5, 19, 31), (10.5, 16.5, 6.5, 19, -31)],
    "Z": [(0, 28, 25, 7, 0), (0, -28, 25, 7, 0), (0, 0, 6.5, 26, -39)],
}


def boxes(ch):
    """(n,5) array: cx, cy, hx, hy [m], yaw [rad]."""
    b = np.array(_B[ch], dtype=np.float64)
    b[:, :4] /= 1000.0
    b[:, 4] = np.radians(b[:, 4])
    return b


def padded_boxes(ch):
    """Exactly NBOX boxes; spares are tiny boxes buried inside the first stroke."""
    b = boxes(ch)
    spare = np.array([[b[0, 0], b[0, 1], 0.001, 0.001, 0.0]])
    return np.concatenate([b] + [spare] * (NBOX - len(b)))


def inertia(ch):
    """mass, com (x,y), diagonal inertia about the com."""
    b = boxes(ch)
    m = DENSITY * 4 * b[:, 2] * b[:, 3] * THICK
    M = m.sum()
    com = (m[:, None] * b[:, :2]).sum(0) / M
    ixx = iyy = izz = 0.0
    for (cx, cy, hx, hy, a), mi in zip(b, m):
        c2, s2 = math.cos(a) ** 2, math.sin(a) ** 2
        xx, yy, zz = (hx * hx * c2 + hy * hy * s2) / 3, (hx * hx * s2 + hy * hy * c2) / 3, THICK ** 2 / 12
        dx, dy = cx - com[0], cy - com[1]
        ixx += mi * (yy + zz + dy * dy); iyy += mi * (xx + zz + dx * dx); izz += mi * (xx + yy + dx * dx + dy * dy)
    return M, com, np.array([ixx, iyy, izz])


def raster(ch, nx=5, ny=7, sub=6):
    """A 5x7 picture of the letter: how much of each 10 mm cell it covers. This is how the policy knows its shape."""
    u = ((np.arange(nx * sub) + .5) / (nx * sub) - .5) * CELL_W; v = ((np.arange(ny * sub) + .5) / (ny * sub) - .5) * CELL_H
    X, Y = np.meshgrid(u, v, indexing="ij"); hit = np.zeros(X.shape, bool)
    for cx, cy, hx, hy, a in boxes(ch):
        x, y = X - cx, Y - cy; c, s = math.cos(a), math.sin(a)
        hit |= (np.abs(c * x + s * y) <= hx) & (np.abs(-s * x + c * y) <= hy)
    return hit.reshape(nx, sub, ny, sub).mean((1, 3)).ravel().astype(np.float32)


SHAPES = np.stack([raster(c) for c in LETTERS])
