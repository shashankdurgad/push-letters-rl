"""Chunky block letters as unions of boxes (metres). Glyph frame: x right, y up, origin at the 50x70 mm cell centre."""
import math
import numpy as np

LETTERS = "HAPYOLIDS"           # every distinct letter in HAPPY HOLIDAYS
CELL_W, CELL_H, THICK = 0.050, 0.070, 0.025
PITCH, ROW_PITCH = 0.072, 0.115
PUSHER_R = 0.007
NBOX = 6
DENSITY = 600.0
SYMMETRIC = set("HOIS")         # look the same turned by 180 degrees

# (cx, cy, half_x, half_y, yaw_deg) in mm
_B = {
    "H": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 0, 11, 7, 0)],
    "A": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 28, 11, 7, 0), (0, -4, 11, 7, 0)],
    "P": [(-18, 0, 7, 35, 0), (7, 28, 18, 7, 0), (7, -3, 18, 7, 0), (18, 12.5, 7, 8.5, 0)],
    "Y": [(0, -16, 7, 19, 0), (-10.5, 16.5, 6.5, 19, 31), (10.5, 16.5, 6.5, 19, -31)],
    "O": [(-18, 0, 7, 35, 0), (18, 0, 7, 35, 0), (0, 28, 11, 7, 0), (0, -28, 11, 7, 0)],
    "L": [(-18, 0, 7, 35, 0), (7, -28, 18, 7, 0)],
    "I": [(0, 0, 7, 35, 0)],
    "D": [(-18, 0, 7, 35, 0), (-2, 28, 9, 7, 0), (-2, -28, 9, 7, 0), (18, 0, 7, 19, 0),
          (11.5, 22, 11, 6.5, -45), (11.5, -22, 11, 6.5, 45)],
    "S": [(0, 28, 25, 7, 0), (0, 0, 25, 7, 0), (0, -28, 25, 7, 0), (-18, 14, 7, 7, 0), (18, -14, 7, 7, 0)],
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
