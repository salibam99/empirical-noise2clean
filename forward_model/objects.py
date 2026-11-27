"""Object rendering (prototype of the Step 4 library).

Shapes are drawn on a supersampled grid (SS x SS per pixel) and averaged, so
edges have the right partial-pixel coverage (no staircase on tilted edges).
Each shape adds thickness (mm) of a material; transmission uses two energy
groups (thermal + epithermal/fast):

    T = (1 - F_FAST) exp(-sum mu_th t) + F_FAST exp(-sum mu_fast t)

F_FAST = 0.12 from the 2 mm Cd sheet plateau. Attenuation coefficients below are
rough, for illustration only (to be refined in Step 4).
"""
import numpy as np

SS = 4
F_FAST = 0.12
# (mu_thermal, mu_fast) in 1/mm, illustrative
MATERIALS = {
    "Cd": (11.0, 0.0),       # 2 mm -> thermal fully absorbed
    "B4C": (5.0, 0.0),
    "Gd": (30.0, 0.0),
    "PE": (0.35, 0.10),      # hydrogenous: also slows/scatters fast neutrons
    "steel": (0.11, 0.03),
    "Al": (0.010, 0.008),
}


class Scene:
    def __init__(self, h, w):
        self.h, self.w = h, w
        y = (np.arange(h * SS) + 0.5) / SS - 0.5
        x = (np.arange(w * SS) + 0.5) / SS - 0.5
        self.Y, self.X = np.meshgrid(y, x, indexing="ij")
        self.thick = {}

    def _add(self, mask, material, t_mm):
        cov = mask.reshape(self.h, SS, self.w, SS).mean((1, 3))
        self.thick[material] = self.thick.get(material, 0) + cov * t_mm

    def _uv(self, cx, cy, angle_deg):
        a = np.radians(angle_deg)
        dx, dy = self.X - cx, self.Y - cy
        return dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)

    def disc(self, cx, cy, r, material, t_mm):
        self._add((self.X - cx) ** 2 + (self.Y - cy) ** 2 < r ** 2, material, t_mm)

    def rect(self, cx, cy, w, h, angle_deg, material, t_mm):
        u, v = self._uv(cx, cy, angle_deg)
        self._add((np.abs(u) < w / 2) & (np.abs(v) < h / 2), material, t_mm)

    def line_pairs(self, cx, cy, pitches, n_bars, length, angle_deg, material, t_mm, gap=12):
        """Groups of n_bars strips (bar width = pitch/2), groups side by side along u."""
        u, v = self._uv(cx, cy, angle_deg)
        total = sum(p * n_bars for p in pitches) + gap * (len(pitches) - 1)
        u0 = -total / 2
        mask = np.zeros_like(u, bool)
        for p in pitches:
            for i in range(n_bars):
                a = u0 + i * p
                mask |= (u >= a) & (u < a + p / 2) & (np.abs(v) < length / 2)
            u0 += p * n_bars + gap
        self._add(mask, material, t_mm)

    def star(self, cx, cy, r, n_spokes, material, t_mm, angle_deg=0.0):
        u, v = self._uv(cx, cy, angle_deg)
        phi = np.arctan2(v, u)
        mask = (np.hypot(u, v) < r) & (np.cos(n_spokes * phi) > 0)
        self._add(mask, material, t_mm)

    def transmission(self):
        a_th = sum(MATERIALS[m][0] * t for m, t in self.thick.items()) if self.thick else 0
        a_f = sum(MATERIALS[m][1] * t for m, t in self.thick.items()) if self.thick else 0
        T = (1 - F_FAST) * np.exp(-a_th) + F_FAST * np.exp(-a_f)
        return np.broadcast_to(T, (self.h, self.w)).astype(np.float32)


# ---------------------------------------------------------------------------
# First random scene generator (prototype for Step 4; ranges to be refined).
def random_scene(rng, h=256, w=256):
    """Random mix of discs, tilted rectangles, line-pair groups and a star.

    Returns (Scene, description list). Tilts are small (|angle| <= 4 deg), as in
    real mounting; thicknesses give T from ~0.1 to ~0.95 per object.
    """
    rng = np.random.default_rng(rng)
    s = Scene(h, w)
    desc = []
    mats = list(MATERIALS)
    t_range = {"Cd": (0.5, 2.0), "B4C": (0.2, 1.0), "Gd": (0.02, 0.1), "PE": (0.5, 8.0),
               "steel": (2.0, 15.0), "Al": (5.0, 40.0)}

    def pick():
        m = mats[rng.integers(len(mats))]
        return m, float(rng.uniform(*t_range[m]))

    for _ in range(rng.integers(2, 6)):
        m, t = pick(); r = float(np.exp(rng.uniform(np.log(3), np.log(min(h, w) / 5))))
        s.disc(rng.uniform(0, w), rng.uniform(0, h), r, m, t); desc.append(f"disc r={r:.0f}px {m} {t:.2f}mm")
    for _ in range(rng.integers(1, 4)):
        m, t = pick()
        a, b = rng.uniform(10, min(h, w) / 2, 2)
        s.rect(rng.uniform(0, w), rng.uniform(0, h), a, b, rng.uniform(-4, 4), m, t)
        desc.append(f"rect {a:.0f}x{b:.0f}px {m} {t:.2f}mm")
    if rng.random() < 0.6:
        m, t = pick()
        pitches = sorted(rng.choice([2, 3, 4, 5, 6, 8, 10, 14, 20], size=rng.integers(3, 6), replace=False))[::-1]
        s.line_pairs(rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h, list(pitches), 3,
                     rng.uniform(30, 80), rng.uniform(-4, 4) + 90 * rng.integers(2), m, t)
        desc.append(f"line pairs {list(map(int, pitches))} px {m} {t:.2f}mm")
    if rng.random() < 0.3:
        m, t = pick(); r = rng.uniform(30, 70)
        s.star(rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h, r, int(rng.integers(8, 20)), m, t,
               rng.uniform(0, 30)); desc.append(f"star r={r:.0f}px {m} {t:.2f}mm")
    return s, desc


def random_z(rng):
    """Object distance (cm): half at contact, half uniform in 0-8 cm."""
    rng = np.random.default_rng(rng)
    return 0.0 if rng.random() < 0.5 else float(rng.uniform(0, 8))
