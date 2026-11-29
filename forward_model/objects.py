"""Object rendering (prototype of the Step 4 library).

Shapes are drawn on a supersampled grid (SS x SS per pixel) and averaged, so
edges have the right partial-pixel coverage (no staircase on tilted edges).
Each shape adds thickness (mm) of a material; transmission uses two energy
groups (thermal + epithermal/fast):

    T = (1 - F_FAST) exp(-sum mu_th t) + F_FAST exp(-sum mu_fast t)

F_FAST = 0.11: true T under the 2 mm Cd sheet after separating the sample-scatter
halo (Step 3, validation/README.md); the raw plateau reads 0.105-0.133. Attenuation coefficients below are
rough, for illustration only (to be refined in Step 4).
"""
import numpy as np

SS = 4
F_FAST = 0.11
# (mu_thermal, mu_fast) in 1/mm, illustrative
MATERIALS = {
    "Cd": (11.0, 0.0),       # 2 mm -> thermal fully absorbed
    "B4C": (5.0, 0.0),
    "Gd": (30.0, 0.0),
    "PE": (0.35, 0.10),      # hydrogenous: also slows/scatters fast neutrons
    "steel": (0.11, 0.03),
    "Al": (0.010, 0.008),
    # absorber of the real Siemens star plate: 1 mm gives T ~ 0.73 (measured, 15 April,
    # Eljen scintillator: plate 0.711 / open 0.971); thermal only, value fitted to that
    "star_plate": (0.358, 0.0),
    # water, illustrative (absorption + removal by scattering; the scattered part that
    # reaches the detector is added separately as a halo, see training/make_dataset.py)
    "water": (0.30, 0.08),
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

    def siemens_star(self, cx, cy, r_out, n_spokes, material, t_mm, angle_deg=0.0,
                     r_in=0.0, plate=None, plate_angle_deg=None):
        """Siemens star: n_spokes absorbing spokes (50 % duty) between r_in and r_out.

        plate: side length (px) of a square plate of the same absorber around the
        star (the real star is cut into a plate: inside the disc the gaps are open).
        Supersampled like every shape, so fine spokes near the centre get the right
        partial coverage (they average to grey, as in a real image).
        """
        u, v = self._uv(cx, cy, angle_deg)
        r = np.hypot(u, v)
        phi = np.arctan2(v, u)
        spokes = np.cos(n_spokes * phi) > 0
        disc = r < r_out
        absorber = disc & (r >= r_in) & spokes
        if plate is not None:
            pa = angle_deg if plate_angle_deg is None else plate_angle_deg
            pu, pv = self._uv(cx, cy, pa)
            in_plate = (np.abs(pu) < plate / 2) & (np.abs(pv) < plate / 2)
            absorber = absorber | (in_plate & ~disc)
        self._add(absorber, material, t_mm)

    def real_star(self, cx, cy, n_spokes=128, angle_deg=4.0, t_mm=1.0):
        """Replica of the CROCUS Siemens star as measured on 15 April 2026: 30 mm square
        plate, star disc 20 mm diameter, centred, tilted ~4 deg. The spoke count is
        NOT resolved in the neutron images: n_spokes is a placeholder until known."""
        self.siemens_star(cx, cy, 99.5, n_spokes, "star_plate", t_mm, angle_deg, plate=303.0)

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
               "steel": (2.0, 15.0), "Al": (5.0, 40.0),
               "star_plate": (0.2, 2.0), "water": (1.0, 8.0)}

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
    if rng.random() < 0.4:
        m, t = pick(); r = float(rng.uniform(30, 150))
        n_sp = int(rng.choice([16, 24, 32, 48, 64, 96, 128]))
        plate = float(rng.uniform(2.05, 3.2) * r) if rng.random() < 0.5 else None
        s.siemens_star(rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h, r, n_sp, m, t,
                       rng.uniform(-4, 4), r_in=float(rng.uniform(0, 0.1) * r), plate=plate)
        desc.append(f"Siemens star r={r:.0f}px {n_sp} spokes {m} {t:.2f}mm" + (" on plate" if plate else ""))
    return s, desc


def random_z(rng):
    """Object distance (cm): half at contact, half uniform in 0-8 cm."""
    rng = np.random.default_rng(rng)
    return 0.0 if rng.random() < 0.5 else float(rng.uniform(0, 8))
