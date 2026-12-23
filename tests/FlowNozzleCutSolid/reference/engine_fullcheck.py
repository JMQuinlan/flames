#!/usr/bin/env python3
"""[2026-12-20] "Does everything look good" check of a planar rocket engine run (input_Rocket_Engine*).

    python3 engine_fullcheck.py <engine_history.csv> <out dir> --t0 1100 <plt dir> [<plt dir> ...]

Uses the per-frame history from engine_analysis.py (exit-plane integrals) plus the plot files over t >= t0:
  mass:    injector mass flow (patch rho*u times the chamber height, both halves) vs exit-plane mass flow, and the
           rate of change of the mass inside the engine (chamber + nozzle, fluid cells, x <= x_exit);
  energy:  injector total-enthalpy flux mdot (cp T + Q Y_fuel + u^2/2) vs exit flux mdot H (Y clipped to [0,1]);
  thrust:  F vs ideal F = mdot u_e + (p_e - p_a) A_e, C_F = F / (p0 A*) vs ideal C_F;
  chamber: p0, rms, the spectrum peaks vs the chamber acoustic modes;
  plume:   shock cells on the centre line: peaks of p(x) per frame -> spacing vs the linear planar value
           L_s = 4 h_j sqrt(M_j^2 - 1) (Pack 1950 / Prandtl; planar form);
  walls:   max T in fluid cells next to the walls vs the burnt T0; cut cells with unphysical Y (the wall_fix leak).
Writes <out>/fullcheck.txt, fullcheck_plume.png, fullcheck_chamber.png.
"""
import argparse, glob, os, sys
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
ap.add_argument("hist"); ap.add_argument("out"); ap.add_argument("plt", nargs="+")
ap.add_argument("--t0", type=float, default=1100.0)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--pe", type=float, default=1.3); ap.add_argument("--ht", type=float, default=12.0)
ap.add_argument("--cr", type=float, default=3.0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
d = RD.design(pe_ratio=a.pe, ht=a.ht, cr=a.cr)
G, CP, Q, P_A = d["gamma"], d["cp"], d["Q"], d["p_a"]
lines = []
def say(s=""):
    print(s); lines.append(s)

# ---------------- history (exit-plane integrals)
H = np.genfromtxt(a.hist, delimiter=",", names=True)
w = H["t"] >= a.t0
m = lambda k: (H[k][w].mean(), H[k][w].std())
say("WINDOW t >= %.0f (%d frames of %d), after the start-up vortex left the box" % (a.t0, w.sum(), len(H)))
mdot_in = d["mdot_injector"] * d["hc"] * 2
mo, mos = m("mdot_exit")
say("MASS    injector %.4f | exit %.4f +- %.4f (%+.2f%% of injector) | design %.4f" % (
    mdot_in, mo, mos, 100 * (mo / mdot_in - 1), d["mdot_full"]))
u_in = d["u_fresh"]; Hin = CP * d["T_fresh"] + Q * 1.0 + 0.5 * u_in ** 2
Ho, Hos = m("H_exit")
say("ENERGY  injector flux %.3f (H_in %.4f) | exit flux %.3f (H_exit %.4f +- %.4f, %+.2f%%) | design H %.4f" % (
    mdot_in * Hin, Hin, mo * Ho, Ho, Hos, 100 * (mo * Ho / (mdot_in * Hin) - 1), CP * d["T0_burnt"]))
F, Fs = m("thrust"); p0, p0s = m("p0_chamber"); pc, pcs = m("p_chamber")
CF = F / (p0 * 2 * d["ht"])
say("THRUST  F %.3f +- %.3f vs ideal %.3f (%+.2f%%) | C_F = F/(p0 A*) = %.4f vs ideal %.4f (%+.2f%%)" % (
    F, Fs, d["thrust_ideal"], 100 * (F / d["thrust_ideal"] - 1), CF, d["CF"], 100 * (CF / d["CF"] - 1)))
say("        F/p0 (removes the chamber-pressure offset) %.3f vs ideal %.3f (%+.2f%%)" % (
    F / p0, d["thrust_ideal"] / d["p0"], 100 * (F / p0 / (d["thrust_ideal"] / d["p0"]) - 1)))
Me, Mes = m("M_exit_axis"); pe, pes = m("pe_axis_over_pa"); pw, pws = m("pe_wall_over_pa")
say("EXIT    M (axis) %.4f +- %.4f vs %.4f | p_e/p_a axis %.4f, wall %.4f vs %.4f" % (Me, Mes, d["Me"], pe, pw, d["pe_ratio"]))
say("CHAMBER p0 %.4f +- %.4f vs %.4f (%+.2f%%; Rayleigh loss in design %.4f) | p rms %.2f%%" % (
    p0, p0s, d["p0"], 100 * (p0 / d["p0"] - 1), d["rayleigh_p0_loss"], 100 * pcs / pc))
say("WALLS   max T next to the walls %.3f vs burnt T0 %.3f" % (np.nanmax(H["maxT_nearwall"][w]), d["T0_burnt"]))

# chamber spectrum
tt = H["t"][w]; pp = H["p_chamber"][w] - pc; dtt = np.median(np.diff(tt))
f = np.fft.rfftfreq(len(tt), dtt); S = np.abs(np.fft.rfft(pp * np.hanning(len(tt)))) * 2 / len(tt) * 2
cb = np.sqrt(G * d["T_chamber"]); L = d["Lc"]; Lt = d["x_throat"]
modes = [("c/4L$_c$", cb / (4 * L)), ("c/2L$_c$", cb / (2 * L)), ("c/L$_c$ (2nd long.)", cb / L), ("c/4L$_{throat}$", cb / (4 * Lt)),
         ("c/2L$_{throat}$", cb / (2 * Lt)), ("1st symmetric transverse c/2h$_c$", cb / (2 * d["hc"]))]
pk = np.argsort(S[1:])[::-1][:4] + 1
say("        spectrum peaks (freq, period, amplitude/p): " + "; ".join(
    "%.4f, %.1f, %.2f%%" % (f[k], 1 / f[k], 100 * S[k] / pc) for k in sorted(pk, key=lambda k: -S[k])))
say("        acoustic modes (burnt c = %.3f): " % cb + "; ".join("%s %.4f (T %.1f)" % (n.replace("$", ""), v, 1 / v) for n, v in modes))
fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
axs[0].plot(tt, H["p_chamber"][w], "-", lw=1.5, label="Numerical, chamber $p$ (axis, $x = L_c/2$)")
axs[0].axhline(d["p_chamber"], color="k", ls="--", lw=1.3, label="Quasi-1-D design %.4f" % d["p_chamber"])
axs[0].set_xlabel("$t$"); axs[0].set_ylabel("$p$"); axs[0].legend(loc="best"); axs[0].grid(True, color="0.9")
axs[0].set_title("Chamber Pressure (Steady Window)")
axs[1].semilogy(f[1:], S[1:] / pc * 100, "-o", ms=3, label="Numerical")
for (n, v), ls in zip(modes, (":", "--", "-", "-.", (0, (5, 2, 1, 2)), (0, (1, 1)))):
    axs[1].axvline(v, color="k", ls=ls, lw=1.2, label=n)
axs[1].set_xlim(0, min(f[-1], 0.15)); axs[1].set_xlabel("frequency (1/$t$)"); axs[1].set_ylabel("amplitude (% of mean $p$)")
axs[1].legend(loc="upper right", ncol=2); axs[1].grid(True, color="0.9"); axs[1].set_title("Chamber Pressure Spectrum")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fullcheck_chamber.png"), dpi=120); plt.close(fig)

# ---------------- plot files over the window: centre line, engine mass, bad species cells
pfs = []
for dd in a.plt:
    pfs += glob.glob(os.path.join(dd, "*cell"))
byt = {}
for pf in sorted(pfs, key=lambda q: int(os.path.basename(q)[:-4])):
    byt[int(os.path.basename(pf)[:-4])] = pf                      # later dirs override duplicate steps
pfs = [byt[k] for k in sorted(byt)][::a.every]
hw, _ = None, None
T_, PC, MC, MENG, NBAD, YFMIN = [], [], [], [], [], []
for pf in pfs:
    ds = yt.load(pf); t = float(ds.current_time)
    if t < a.t0: continue
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions); g = lambda k: cg["boxlib", k].d[:, :, 0]
    p, r, u, v, phi, YF, YP, YA = (g(k) for k in ("pressure", "density", "velocityx", "velocityy", "phi",
                                                   "Y_Fuel", "Y_Product", "Y_Air"))
    n = ds.domain_dimensions; x = np.arange(n[0]) + 0.5; y = np.arange(n[1]) + 0.5
    if hw is None:
        hw, _ = RD.contour(x, d)
        inside = (phi >= 0.5) & (x[:, None] <= d["x_exit"]) & (y[None, :] <= hw[:, None])
    fl = phi >= 0.5
    T_.append(t); PC.append(p[:, 0] / P_A)
    MC.append(np.hypot(u[:, 0], v[:, 0]) / np.sqrt(G * p[:, 0] / r[:, 0]))
    MENG.append(2 * np.sum(r[inside]))
    bad = fl & ((YF < -0.01) | (YF > 1.01) | (np.abs(YF + YP + YA - 1) > 0.01))
    NBAD.append(bad.sum()); YFMIN.append(YF[fl].min())
T_ = np.array(T_); PC = np.array(PC); MC = np.array(MC); MENG = np.array(MENG)
say("FRAMES  %d plot files in the window (t %.0f..%.0f)" % (len(T_), T_[0], T_[-1]))
dM = np.polyfit(T_, MENG, 1)[0]
say("MASS    engine interior mass %.3f +- %.3f, drift dM/dt = %+.2e (= %+.3f%% of mdot)" % (
    MENG.mean(), MENG.std(), dM, 100 * dM / mdot_in))
say("SPECIES bad cells (Y outside [0,1] or sum != 1): %d .. %d; min Y_Fuel %.2f (wall_fix leak, cut cells)" % (
    min(NBAD), max(NBAD), min(YFMIN)))

# shock cells: compression peaks of the centre-line pressure downstream of the exit
xe = d["x_exit"]; Ls = d["shock_cell_length"]
from scipy.signal import find_peaks
sp_all, first = [], []
for row in PC:
    j0 = int(xe) + 2
    pk_, _ = find_peaks(row[j0:], prominence=0.25, distance=40)
    xs = x[j0:][pk_]
    if len(xs) >= 2: sp_all += list(np.diff(xs))
    if len(xs): first.append(xs[0])
sp_all = np.array(sp_all)
pm = PC.mean(axis=0); ps = PC.std(axis=0)
pk_m, _ = find_peaks(pm[int(xe) + 2:], prominence=0.05, distance=40); xm = x[int(xe) + 2:][pk_m]
say("PLUME   linear planar shock-cell length L_s = 4 h_j sqrt(M_j^2-1) = %.1f (h_j %.2f, M_j %.3f)" % (Ls, d["hj"], d["Mj"]))
say("        per-frame centre-line compression peaks: spacing median %.1f, mean %.1f +- %.1f (n=%d) -> %+.1f%% vs L_s" % (
    np.median(sp_all), sp_all.mean(), sp_all.std(), len(sp_all), 100 * (np.median(sp_all) / Ls - 1)))
say("        first compression peak (median) at x = %.1f, i.e. %.1f past the exit (linear: L_s/2 = %.1f for the 1st"
    " axis crossing)" % (np.median(first), np.median(first) - xe, Ls / 2))
pn_m, _ = find_peaks(-pm[int(xe) + 2:], prominence=0.05, distance=40); xn = x[int(xe) + 2:][pn_m]
say("        time-mean centre-line p minima at x = " + ", ".join("%.0f" % q for q in xn) +
    ("; spacing " + ", ".join("%.0f" % q for q in np.diff(xn)) if len(xn) > 1 else "") +
    "  (linear: minima at x_e + (k+1/2) L_s = " + ", ".join("%.0f" % (xe + (k + .5) * Ls) for k in range(4)) + ")")
say("        time-mean centre-line p peaks at x = " + ", ".join("%.0f" % q for q in xm) +
    ("; spacing " + ", ".join("%.0f" % q for q in np.diff(xm)) if len(xm) > 1 else ""))

fig, axs = plt.subplots(3, 1, figsize=(13, 11), sharex=False)
ax = axs[0]
ax.fill_between(x, pm - ps, pm + ps, color="C3", alpha=0.2, lw=0)
ax.plot(x, pm, "-", color="C3", lw=1.8, label="Numerical, time mean $\\pm$ 1 sd")
ax.axhline(1, color="0.4", lw=1.0); ax.axvline(xe, color="0.5", ls=":", lw=1.2)
for k in range(1, 6):
    if xe + k * Ls < x[-1]:
        ax.axvline(xe + k * Ls, color="k", ls="--", lw=1.1, label="Linear theory $x_e + k L_s$" if k == 1 else None)
ax.set_yscale("log"); ax.set_ylim(0.2, 15); ax.set_xlim(0, x[-1]); ax.set_ylabel("$p/p_a$ (centre line)")
ax.legend(loc="upper right"); ax.grid(True, color="0.9"); ax.set_title("Centre-Line Pressure And Shock Cells")
ax = axs[1]
ax.plot(x, MC.mean(axis=0), "-", lw=1.8, label="Numerical, time mean")
ax.axhline(d["Mj"], color="k", ls="--", lw=1.2, label="Fully expanded $M_j$ = %.3f" % d["Mj"])
ax.axhline(d["Me"], color="k", ls=":", lw=1.2, label="Design exit $M_e$ = %.3f" % d["Me"])
ax.set_xlim(0, x[-1]); ax.set_ylim(0, 4); ax.set_xlabel("$x$"); ax.set_ylabel("$M$ (centre line)")
ax.legend(loc="upper right"); ax.grid(True, color="0.9"); ax.set_title("Centre-Line Mach Number")
ax = axs[2]
im = ax.pcolormesh(x, T_, np.log10(np.maximum(PC, 1e-3)), shading="auto", cmap="RdBu_r", vmin=-0.7, vmax=0.7)
fig.colorbar(im, ax=ax, label="$\\log_{10}(p/p_a)$ (centre line)", pad=0.01)
for k in range(0, 6):
    if xe + k * Ls < x[-1]: ax.axvline(xe + k * Ls, color="k", ls="--", lw=1.0)
ax.set_xlim(0, x[-1]); ax.set_xlabel("$x$"); ax.set_ylabel("$t$")
ax.set_title("Centre-Line Pressure, $x$-$t$ (Dashed: Linear $x_e + k L_s$)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fullcheck_plume.png"), dpi=120); plt.close(fig)
open(os.path.join(a.out, "fullcheck.txt"), "w").write("\n".join(lines) + "\n")
