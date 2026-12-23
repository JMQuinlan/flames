#!/usr/bin/env python3
"""[2026-12-21] Unit-consistency test of the SI deck generator (make_rocket_engine_si.py).

    python3 si_check.py <solver-unit plotfile> <SI plotfile> [--R 287 --Ta 300 --pa 101325 --throat 0.05 --ht 12]

The SI deck of the OLD design (--p0-atm 10 --T0 2800 --R 287 --theta-div 12 --cells 4 --box short --xhi-lo 104
--xhi-relax-u -1) must be the same flow as input_Rocket_Engine_Short.  Both runs stop at the same scaled time; each
SI field divided by its scale is compared with the solver-unit field (max |diff| / max |field|).  Exact equality is
not expected (the scaled floating-point numbers differ), but every difference must stay at round-off growth.
"""
import argparse, math, sys
import numpy as np
import yt
yt.set_log_level(40)
ap = argparse.ArgumentParser()
ap.add_argument("nd"); ap.add_argument("si")
ap.add_argument("--R", type=float, default=287.0); ap.add_argument("--Ta", type=float, default=300.0)
ap.add_argument("--pa", type=float, default=101325.0); ap.add_argument("--throat", type=float, default=0.05)
ap.add_argument("--ht", type=float, default=12.0)
a = ap.parse_args()
L = a.throat / (2 * a.ht); US = math.sqrt(a.R * a.Ta); PS = 10 * a.pa; RHOS = PS / (a.R * a.Ta); TS = L / US
scale = {"pressure": PS, "density": RHOS, "velocityx": US, "velocityy": US, "T": a.Ta, "phi": 1.0,
         "Y_Fuel": 1.0, "Y_Product": 1.0, "Y_Air": 1.0, "Mach_Number": 1.0}
dn, ds = yt.load(a.nd), yt.load(a.si)
tn, ts = float(dn.current_time), float(ds.current_time) / TS
print("time: solver units %.6f, SI %.6e s = %.6f t*  (rel diff %.1e)" % (tn, float(ds.current_time), ts, abs(ts - tn) / max(tn, 1e-30)))
cn = dn.covering_grid(0, dn.domain_left_edge, dn.domain_dimensions)
ds.force_periodicity(); cs = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
names = {f[1] for f in dn.field_list}
worst = 0.0
for k, s in scale.items():
    if k not in names: continue
    A = cn["boxlib", k].d; B = cs["boxlib", k].d / s
    if k == "phi":
        A = A[1:-1, 1:-1]; B = B[1:-1, 1:-1]
    ref = max(np.abs(A).max(), 1e-30)
    e = np.abs(A - B).max() / ref
    worst = max(worst, e)
    print("  %-12s max|diff|/max|field| = %.3e" % (k, e))
print("WORST %.3e -> %s" % (worst, "PASS (round-off level)" if worst < 1e-6 else "CHECK: larger than round-off"))
