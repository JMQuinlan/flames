#!/usr/bin/env python3
"""[2026-12-20] Performance analysis of the planar rocket engine runs (input_Rocket_Engine*), against the quasi-1-D
design of reference/rocket_design.py.

    python3 tests/FlowNozzleCutSolid/reference/engine_analysis.py <plt dir>[,<plt dir 2>...] <out dir> [--pe 1.3 --ht 12 --cr 3]

Per frame (centre line = y = 0 row; exit plane = the last cell column before the lip, x = x_exit - 0.5):
  chamber p (axis, mid-chamber) and its stagnation value p0 = p (1 + (g-1)/2 M^2)^(g/(g-1));
  exit-plane integrals over the nozzle (|y| < h_e, both halves): mass flow mdot = 2 int rho u dy, thrust
  F = 2 int (rho u^2 + p - p_a) dy, total-enthalpy flux / mdot (H = cp T + u^2/2 + Q Y_Fuel);
  exit Mach and pressure on the axis and at the wall; max T in the fluid next to the walls (cut-cell check).
Writes <out>/engine_history.csv and engine_history.png (each against the design value), and engine_spectrum.png
(chamber-pressure spectrum over the second half of the run: acoustic modes vs the chamber 1/4-wave and the
longitudinal mode estimates f = c/(4 L) and c/(2 L)).
"""
import glob, os, sys, argparse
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
ap.add_argument("--pe", type=float, default=1.3); ap.add_argument("--ht", type=float, default=12.0)
ap.add_argument("--cr", type=float, default=3.0); ap.add_argument("--maxsteps", default="")
a = ap.parse_args()
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr)
G, R, CP, Q, P_A = RD.G, RD.R, RD.CP, RD.Q, d["p_a"]
os.makedirs(a.out, exist_ok=True)
dirs = a.plt.split(","); lim = (a.maxsteps.split(",") + [""] * len(dirs))[:len(dirs)]
pfs = sorted(sum(([q for q in glob.glob(os.path.join(dd, "*cell"))
                   if not lim[k] or int(os.path.basename(q)[:-4]) <= int(lim[k])] for k, dd in enumerate(dirs)), []),
             key=lambda q: int(os.path.basename(q)[:-4]))
rows = []
for pf in pfs:
    ds = yt.load(pf); cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    g = lambda k: cg["boxlib", k].d[:, :, 0]
    p, r, u, v, T, phi, YF = g("pressure"), g("density"), g("velocityx"), g("velocityy"), g("T"), g("phi"), g("Y_Fuel")
    n = ds.domain_dimensions; dx = (ds.domain_right_edge.d[0] - ds.domain_left_edge.d[0]) / n[0]
    x = (np.arange(n[0]) + 0.5) * dx; y = (np.arange(n[1]) + 0.5) * dx
    ic = np.argmin(np.abs(x - 0.5 * d["Lc"])); ie = np.argmin(np.abs(x - (d["x_exit"] - 0.5)))
    c = np.sqrt(G * np.maximum(p, 1e-12) / np.maximum(r, 1e-12)); M = np.hypot(u, v) / c
    pc = p[ic, 0]; p0c = pc * (1 + 0.5 * (G - 1) * M[ic, 0] ** 2) ** (G / (G - 1))
    m = (phi[ie] >= 0.5) & (y < d["he"] + 0.5)
    mdot = 2 * np.sum((r * u)[ie][m]) * dx
    F = 2 * np.sum((r * u * u + p - P_A)[ie][m]) * dx
    H = CP * T + 0.5 * (u * u + v * v) + Q * np.clip(YF, 0.0, 1.0)   # clip: a few cut cells carry unphysical Y_Fuel (see notes)
    hflux = 2 * np.sum((r * u * H)[ie][m]) * dx / max(mdot, 1e-30)
    jw = np.where(m)[0][-1]
    hwall, _ = RD.contour(x, d)
    nearwall = (phi >= 0.5) & (np.abs(y[None, :] - hwall[:, None]) < 3) & (x[:, None] <= d["x_exit"])
    rows.append((float(ds.current_time), pc, p0c, mdot, F, hflux, M[ie, 0], p[ie, 0] / P_A, p[ie, jw] / P_A,
                 T[nearwall].max() if nearwall.any() else np.nan))
A = np.array(rows)
hdr = "t,p_chamber,p0_chamber,mdot_exit,thrust,H_exit,M_exit_axis,pe_axis_over_pa,pe_wall_over_pa,maxT_nearwall"
np.savetxt(os.path.join(a.out, "engine_history.csv"), A, delimiter=",", header=hdr, comments="")
H_design = CP * d["T0_burnt"]
spec = [("p0_chamber", 2, d["p0"], "chamber $p_0$"), ("mdot_exit", 3, d["mdot_full"], r"$\dot m$ (exit)"),
        ("thrust", 4, d["thrust_ideal"], "thrust (per depth)"), ("H_exit", 5, H_design, "$H$ (exit, flux-avg)"),
        ("M_exit_axis", 6, d["Me"], "exit $M$ (axis)"), ("pe/pa", 7, d["pe_ratio"], "$p_e/p_a$ (axis)")]
fig, axs = plt.subplots(len(spec), 1, figsize=(10, 2.6 * len(spec)), sharex=True)
for ax, (k, j, ref, lab) in zip(axs, spec):
    ax.plot(A[:, 0], A[:, j], "-", lw=1.8, label="Numerical")
    ax.axhline(ref, color="k", ls="--", lw=1.3, label="Quasi-1-D design %.4g" % ref)
    if k == "pe/pa": ax.plot(A[:, 0], A[:, 8], "-", lw=1.2, color="C2", label="Numerical, at the wall")
    ax.set_ylabel(lab); ax.legend(loc="best"); ax.grid(True, color="0.9")
axs[-1].set_xlabel("$t$"); axs[0].set_title("Planar Rocket Engine Performance Against Quasi-1-D Theory")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "engine_history.png"), dpi=120); plt.close(fig)
half = A[A[:, 0] >= 0.5 * A[-1, 0]]
if len(half) > 16:
    tt = half[:, 0]; ppc = half[:, 1] - half[:, 1].mean(); dtt = np.median(np.diff(tt))
    f = np.fft.rfftfreq(len(tt), dtt); S = np.abs(np.fft.rfft(ppc * np.hanning(len(tt))))
    cb = np.sqrt(G * R * d["T_chamber"]); L = d["x_throat"]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.semilogy(f[1:], S[1:], "-o", ms=3, label="Numerical, chamber $p$ (axis)")
    for fr, ls, lab in ((cb / (4 * L), ":", "$c/4L$ (closed-choked 1/4 wave)"), (cb / (2 * L), "--", "$c/2L$")):
        ax.axvline(fr, color="k", ls=ls, lw=1.2, label=lab)
    ax.set_xlabel("frequency (1/t)"); ax.set_ylabel("amplitude"); ax.legend(); ax.grid(True, color="0.9")
    ax.set_title("Chamber Pressure Spectrum (Second Half Of The Run)")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "engine_spectrum.png"), dpi=120); plt.close(fig)
last = half if len(half) else A[-3:]
mean = last.mean(axis=0); sd = last.std(axis=0)
print("frames %d, t %.1f..%.1f; averages over t >= %.1f:" % (len(A), A[0, 0], A[-1, 0], last[0, 0]))
for k, j, ref, lab in spec:
    print("  %-12s %9.4f +- %.4f   design %9.4f   (%+.2f%%)" % (k, mean[j], sd[j], ref, 100 * (mean[j] / ref - 1)))
print("  chamber p (axis) %.4f +- %.4f (rms %.2f%%); max T next to the walls %.2f (design T0 %.3f)" % (
    mean[1], sd[1], 100 * sd[1] / mean[1], np.nanmax(last[:, 9]), d["T0_burnt"]))
