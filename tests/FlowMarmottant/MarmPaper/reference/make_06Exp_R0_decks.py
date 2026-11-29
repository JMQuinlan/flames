#!/usr/bin/env python3
"""
make_06Exp_R0_decks -- writes the 06Exp radius sweep ../input_06Exp_Cattaneo_R0_<a>p<bc> from
../input_06Exp_Cattaneo_HighPa (the R0 = 2.95 um, l = 1 bubble of Cattaneo Extended Data Fig. 3a).

Purpose: the shape modes l = 1 .. 6 of Cattaneo et al. (2025) Fig. 3a-f / 3g (l grows with R0) and the jets of
Extended Data Fig. 3b (l = 2) and 3c (l = 4), in the same 06Exp configuration (full 3-D bubble under the no-slip
wall, the same drive p_a = 142.3 kPa and envelope, shell, gas, numerics).  Only R0 changes physically.

Similarity scaling: every LENGTH of the mesh is scaled by s = R0 / 2.95 um -- domain (prob_lo/hi), base and finest dx
(n_cell and max_level unchanged), eps, NSCBC L_ref, the bubble-wall gap (0.60 um * s = 2.6 eps) -- so every run has
the same grid in units of R0 (R0/dx_finest = 25.6, eps/dx = 2, box 20 R0) and the same cell count as 06Exp HighPa.
dt follows dx (acoustic), so a run needs ~1/s of the 06Exp steps per us.  Physical constants are NOT scaled
(p_a, frequency, sigma, chi, kappa_s, mu, k): the radius-dependent physics (resonance, Laplace pressure, shell
stiffness / R, viscous damping / R^2) is what the sweep is for.
The box is 20 R0 = 59 .. 170 um half width, << the 1.48 mm wavelength for every R0 (uniform drive, as 06Exp).

Radii: the three Extended Data Fig. 3 bubbles measured by make_cattaneo2025_fig3.py (3.31 l = 2 parabolic,
4.46 l = 2 conical, 5.83 l = 4) and the middle of the Fig. 3g bands of l = 3, 4, 5, 6 not covered by them
(5.40, 6.50, 7.60, 8.50).  R0 = 2.95 (l = 1, Extended Data Fig. 3a) is input_06Exp_Cattaneo_HighPa itself.

    python3 make_06Exp_R0_decks.py                 # all radii
    python3 make_06Exp_R0_decks.py 4.46 5.83       # selected radii [um]
"""
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(_HERE, "..", "input_06Exp_Cattaneo_HighPa"))
R0_BASE = 2.95e-6
SWEEP = {   # R0 [um]: why
    3.31: "Cattaneo Extended Data Fig. 3b (lower), l = 2 single parabolic collapse",
    4.46: "Cattaneo Extended Data Fig. 3b (upper), l = 2 double conical collapse",
    5.40: "Cattaneo Fig. 3g, middle of the l = 3 band (5.2 .. 6.1 um)",
    5.83: "Cattaneo Extended Data Fig. 3c, l = 4 multiple conical collapses",
    6.50: "Cattaneo Fig. 3g, middle of the l = 4 band (6.0 .. 6.9 um)",
    7.60: "Cattaneo Fig. 3g, middle of the l = 5 band (7.2 .. 8.1 um)",
    8.50: "Cattaneo Fig. 3g, middle of the l = 6 band (8.0 .. 8.8 um)",
}


def tag(r_um):
    return ("%.2f" % r_um).replace(".", "p")


def _vec(s, f):
    return " ".join("%.6e" % (float(v) * f) for v in s.split())


def make(r_um):
    R0 = r_um * 1e-6
    s = R0 / R0_BASE
    name = "06Exp_Cattaneo_R0_" + tag(r_um)
    src = open(BASE).read().splitlines()
    out = []
    dx0 = 1.84375e-6 * s
    for ln in src:
        key = ln.split("=")[0].strip() if "=" in ln and not ln.lstrip().startswith("#") else None
        if key == "plot_file":
            ln = re.sub(r"output_06Exp_Cattaneo_HighPa", "output_" + name, ln)
        elif key in ("geometry.prob_lo", "geometry.prob_hi"):
            val, _, com = ln.split("=", 1)[1].partition("#")
            ln = "%-20s = %s" % (key, _vec(val, s))
            if key == "geometry.prob_hi":
                ln += "   # top face = rigid substrate, %.3f um above the bubble centre (gap %.3f um = 2.6 eps)" % (
                    3.55 * s, 0.60 * s)
        elif key == "amr.n_cell":
            ln = "amr.n_cell           = 64 64 40     # base dx %.6e in all directions; finest dx %.6e (R0/dx 25.6)" % (
                dx0, dx0 / 16)
        elif key == "eta.ic.expression.constant.epsilon":
            ln = "eta.ic.expression.constant.epsilon = %.6e    # eps/dx_finest = 2" % (2.304688e-07 * s)
        elif key in ("eta.ic.expression.constant.R0", "pressure0.ic.expression.constant.R0"):
            ln = "%s = %.6e" % (ln.split("=")[0].rstrip(), R0)
        elif key in ("marmottant.R0", "marmottant.R_buckling"):
            val, _, com = ln.split("=", 1)[1].partition("#")
            ln = "%-22s = %.6e  #%s" % (key, R0, com)
        elif key is not None and re.match(r"nscbc\.\w+\.L_ref$", key):
            ln = "%-18s = %.6e" % (key, 1.84375e-7 * s)
        out.append(ln)
    hdr = ["# ===== 06Exp R0 sweep: R0 = %.2f um  (%s)" % (r_um, SWEEP.get(r_um, "radius sweep")),
           "# Written by reference/make_06Exp_R0_decks.py from input_06Exp_Cattaneo_HighPa: identical physics and numerics,",
           "#   only R0 changed (%.2f um, was 2.95) and every mesh length scaled by s = R0/2.95 um = %.4f (domain, dx, eps," % (r_um, s),
           "#   NSCBC L_ref, bubble-wall gap): the same grid in units of R0 (R0/dx 25.6, eps/dx 2, box 20 R0) and the same",
           "#   cell count as 06Exp HighPa; ~%.2fx its steps per us.  p_a = 142.3 kPa, 1 MHz, measured envelope (unchanged)." % (1 / s),
           "# Compare: Cattaneo Fig. 3g (l against R0) and Extended Data Fig. 3 (reference/cattaneo_06_modes_R0.py,",
           "#   reference/cattaneo_06_ed3.py, analysis reference/analyze_06Exp_Cattaneo_R0.py --r0 %.2f)." % r_um,
           "#   Their Fig. 3 / ED Fig. 3 bubbles sit on a soft PEG hydrogel (here the same no-slip wall as 06Exp) and the",
           "#   paper does not give p_a for them (jetting needs ~50 kPa at resonance, R0 ~3.5 um, to ~200 kPa, their Fig. 4c).",
           "# ===== The 06Exp HighPa header follows (R0 = 2.95 um numbers in it refer to that deck).", "#"]
    path = os.path.normpath(os.path.join(_HERE, "..", "input_" + name))
    with open(path, "w") as f:
        f.write("\n".join(hdr + out) + "\n")
    print("wrote %s  (s = %.4f, half width %.1f um, finest dx %.4g um, wall %.3f um above the centre)"
          % (path, s, 59.0 * s, dx0 / 16 * 1e6, 3.55 * s))
    return path


if __name__ == "__main__":
    radii = [float(v) for v in sys.argv[1:]] or sorted(SWEEP)
    for r in radii:
        make(r)
