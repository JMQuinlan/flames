#!/usr/bin/env python3
"""[2026-12-21] Performance of an SI rocket-engine run (input_Rocket_Engine_SI*, make_rocket_engine_si.py) against
the quasi-1-D design, in SI units.

    python3 si_engine_analysis.py <plt dir> <out dir> [generator options: --p0-atm 40 --T0 3300 ...] [--every n]

Per frame: chamber pressure (axis, x = Lc/2) and stagnation pressure; exit-plane (x_e - dx/2, |y| < h_e, both
halves) mass flow (kg/(s m)), thrust F = int (rho u^2 + p - p_a) dy (N/m), flux-averaged total enthalpy
H = cp T + u^2/2 + Q Y_Fuel (Y clipped to [0,1]) vs cp T0; exit M and p_e/p_a on the axis; max T next to the walls.
Writes <out>/si_history.csv, si_history.png and prints averages over the second half against the design.
"""
import argparse, glob, math, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rocket_design as RD
yt.set_log_level(40)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
ap = argparse.ArgumentParser()
ap.add_argument("plt"); ap.add_argument("out")
for k, v in (("--p0-atm", 40.0), ("--T0", 3300.0), ("--Tf", 300.0), ("--Ta", 300.0), ("--pa", 101325.0), ("--R", 378.0),
             ("--gamma", 1.2), ("--throat", 0.05), ("--ht", 12.0), ("--pe", 1.3), ("--cr", 3.0), ("--theta-div", 18.0)):
    ap.add_argument(k, type=float, default=v)
ap.add_argument("--every", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
g = a.gamma
RD.G, RD.CP, RD.CV = g, g / (g - 1), 1 / (g - 1); RD.R = RD.CP - RD.CV
RD.Q = RD.CP * (a.T0 - a.Tf) / a.Ta
TS, PS, RS = a.Ta, 10.0 * a.pa, a.R; US = math.sqrt(RS * TS); RHOS = PS / (RS * TS); L = a.throat / (2 * a.ht)
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr, p0=a.p0_atm * 101325.0 / PS, p_a=0.1, T_a=1.0, T_fresh0=a.Tf / a.Ta,
              theta_div=a.theta_div)
CP_SI = RD.CP * RS; Q_SI = RD.Q * US * US; PA = a.pa
des = dict(p_chamber=d["p_chamber"] * PS, p0=d["p0"] * PS, mdot=d["mdot_full"] * RHOS * US * L,
           thrust=d["thrust_ideal"] * PS * L, H=CP_SI * a.T0, Me=d["Me"], pe=a.pe)
xs_exit, he, Lc = d["x_exit"] * L, d["he"] * L, d["Lc"] * L
pfs = sorted(glob.glob(os.path.join(a.plt, "*cell")), key=lambda q: int(os.path.basename(q)[:-4]))[::a.every]
rows = []
for pf in pfs:
    ds = yt.load(pf); ds.force_periodicity()
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions); gg = lambda k: cg["boxlib", k].d[:, :, 0]
    p, r, u, v, T, phi, YF = (gg(k) for k in ("pressure", "density", "velocityx", "velocityy", "T", "phi", "Y_Fuel"))
    n = ds.domain_dimensions; x = (np.arange(n[0]) + 0.5) * L; y = (np.arange(n[1]) + 0.5) * L
    ic = np.argmin(np.abs(x - 0.5 * Lc)); ie = np.argmin(np.abs(x - (xs_exit - 0.5 * L)))
    c = np.sqrt(g * np.maximum(p, 1e-30) / np.maximum(r, 1e-30)); M = np.hypot(u, v) / c
    pc = p[ic, 0]; p0c = pc * (1 + 0.5 * (g - 1) * M[ic, 0] ** 2) ** (g / (g - 1))
    msk = (phi[ie] >= 0.5) & (y < he + 0.5 * L)
    mdot = 2 * np.sum((r * u)[ie][msk]) * L
    F = 2 * np.sum((r * u * u + p - PA)[ie][msk]) * L
    Hh = CP_SI * T + 0.5 * (u * u + v * v) + Q_SI * np.clip(YF, 0, 1)
    H = 2 * np.sum((r * u * Hh)[ie][msk]) * L / max(mdot, 1e-30)
    hw, _ = RD.contour(x / L, d); hw = hw * L
    nw = (phi >= 0.5) & (np.abs(y[None, :] - hw[:, None]) < 3 * L) & (x[:, None] <= xs_exit)
    rows.append((float(ds.current_time) * 1e3, pc, p0c, mdot, F, H, M[ie, 0], p[ie, 0] / PA, T[nw].max() if nw.any() else np.nan))
A = np.array(rows)
np.savetxt(os.path.join(a.out, "si_history.csv"), A, delimiter=",", comments="",
           header="t_ms,p_chamber_Pa,p0_chamber_Pa,mdot_kg_s_m,thrust_N_m,H_J_kg,M_exit_axis,pe_over_pa,maxT_nearwall_K")
spec = [(2, des["p0"] / 1e6, 1e-6, "chamber $p_0$ (MPa)"), (3, des["mdot"], 1, r"$\dot m$ (kg s$^{-1}$ m$^{-1}$)"),
        (4, des["thrust"] / 1e3, 1e-3, "thrust (kN/m)"), (5, des["H"] / 1e6, 1e-6, "$H$ (MJ/kg)"),
        (6, des["Me"], 1, "exit $M$ (axis)"), (7, des["pe"], 1, "$p_e/p_a$ (axis)")]
fig, axs = plt.subplots(len(spec), 1, figsize=(10, 2.6 * len(spec)), sharex=True)
for ax, (j, ref, sc, lab) in zip(axs, spec):
    ax.plot(A[:, 0], A[:, j] * sc, "-", lw=1.8, label="Numerical")
    ax.axhline(ref, color="k", ls="--", lw=1.3, label="Quasi-1-D design %.4g" % ref)
    ax.set_ylabel(lab); ax.legend(loc="best"); ax.grid(True, color="0.9")
axs[-1].set_xlabel("$t$ (ms)"); axs[0].set_title("Rocket Engine (%g atm, %g K) Performance Against Quasi-1-D Theory" % (a.p0_atm, a.T0))
fig.tight_layout(); fig.savefig(os.path.join(a.out, "si_history.png"), dpi=120); plt.close(fig)
h = A[A[:, 0] >= 0.5 * A[-1, 0]]
mn, sd = h.mean(axis=0), h.std(axis=0)
print("frames %d, t %.3f..%.3f ms; averages over t >= %.3f ms:" % (len(A), A[0, 0], A[-1, 0], h[0, 0]))
for j, ref, sc, lab in spec:
    print("  %-28s %10.4g +- %-9.3g design %10.4g  (%+.2f%%)" % (lab, mn[j] * sc, sd[j] * sc, ref, 100 * (mn[j] * sc / ref - 1)))
print("  chamber p rms %.2f%%; max T next to the walls %.0f K (T0 %.0f K)" % (100 * sd[1] / mn[1], np.nanmax(h[:, 8]), a.T0))
