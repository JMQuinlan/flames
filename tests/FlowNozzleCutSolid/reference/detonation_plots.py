#!/usr/bin/env python3
"""[2026-12-17] Plots of the nozzle detonation (input_Detonation).

    python3 tests/FlowNozzleCutSolid/reference/detonation_plots.py <plot_file dir> [<out dir>]

Writes  <out>/det_snapshots.png  pressure (log) with the burnt-gas boundary Y_Product = 0.5, solid grey;
        <out>/det_fronts.png     centreline shock and flame positions vs time, both waves;
        <out>/det_speed.png      wave speed relative to the incoming fresh gas vs position, against the local CJ speed
                                 D_CJ(T_fresh) (one-step CJ, perfect gas) -- a detonation runs at ~D_CJ with the flame
                                 on the shock; a decoupled wave slows and the flame falls behind the shock;
        <out>/det_fronts.csv     the numbers.
Shock = outermost centreline cell where p > 1.5 x the steady (frame 0) pressure; flame = outermost Y_Product > 0.5.
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import yt

yt.set_log_level(40)
G, Q, R = 1.2, 50.0, 1.0
XT = 60.0
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})


def d_cj(T):
    h = (G * G - 1) * Q / (2 * G * R * T)
    return (np.sqrt(1 + h) + np.sqrt(h)) * np.sqrt(G * R * T)


def load(pf):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    f = {k: cg["boxlib", k].d[:, :, 0] for k in ("pressure", "Y_Product", "phi", "velocityx", "T")}
    lo, hi = ds.domain_left_edge.d, ds.domain_right_edge.d
    x = np.linspace(lo[0], hi[0], ds.domain_dimensions[0] + 1)
    y = np.linspace(lo[1], hi[1], ds.domain_dimensions[1] + 1)
    return float(ds.current_time), 0.5 * (x[1:] + x[:-1]), 0.5 * (y[1:] + y[:-1]), f


def main(d, out):
    os.makedirs(out, exist_ok=True)
    pfs = sorted(glob.glob(os.path.join(d, "*cell")))
    frames = [load(p) for p in pfs]
    t0, x, y, f0 = frames[0]
    jc = len(y) // 2                                      # centreline row (y = +dy/2)
    p0c, u0c, T0c = f0["pressure"][:, jc], f0["velocityx"][:, jc], f0["T"][:, jc]
    fresh = np.abs(x - XT) >= 5.0
    rows = []
    for t, _, _, f in frames[1:]:
        pc, yc = f["pressure"][:, jc], f["Y_Product"][:, jc]
        sh = (pc > 1.5 * p0c)
        fl = yc > 0.5
        up = x < XT; dn = x > XT
        xs_u = x[up & sh].min() if (up & sh).any() else np.nan
        xs_d = x[dn & sh].max() if (dn & sh).any() else np.nan
        xf_u = x[up & fl].min() if (up & fl).any() else np.nan
        xf_d = x[dn & fl].max() if (dn & fl).any() else np.nan
        pk_u = pc[up & sh].max() if (up & sh).any() else np.nan
        pk_d = pc[dn & sh].max() if (dn & sh).any() else np.nan
        uc, Tc = f["velocityx"][:, jc], f["T"][:, jc]
        ahead = lambda xs, sgn: (np.interp(xs + sgn * 4 * (x[1] - x[0]), x, uc), np.interp(xs + sgn * 4 * (x[1] - x[0]), x, Tc),
                                 np.interp(xs + sgn * 4 * (x[1] - x[0]), x, pc)) if np.isfinite(xs) else (np.nan,) * 3
        ua_u, Ta_u, pa_u = ahead(xs_u, -1); ua_d, Ta_d, pa_d = ahead(xs_d, +1)
        rows.append((t, xs_u, xf_u, xs_d, xf_d, pk_u, pk_d, ua_u, Ta_u, pa_u, ua_d, Ta_d, pa_d))
    A = np.array(rows)
    np.savetxt(os.path.join(out, "det_fronts.csv"), A, delimiter=",",
               header="t,shock_up,flame_up,shock_dn,flame_dn,pmax_up,pmax_dn,u_ahead_up,T_ahead_up,p_ahead_up,u_ahead_dn,T_ahead_dn,p_ahead_dn", comments="")

    # ---- snapshots
    sel = np.unique(np.linspace(1, len(frames) - 1, 6).round().astype(int))
    fig, axs = plt.subplots(len(sel), 1, figsize=(10, 2.05 * len(sel) + 0.8), sharex=True)
    for ax, k in zip(np.atleast_1d(axs), sel):
        t, _, _, f = frames[k]
        p = np.ma.masked_where(f["phi"] < 0.5, f["pressure"])
        im = ax.pcolormesh(x, y, p.T, norm=LogNorm(0.1, 60), cmap="inferno", shading="auto")
        ax.contourf(x, y, (f["phi"] < 0.5).T.astype(float), levels=[0.5, 1.5], colors=["0.7"])
        ax.contour(x, y, np.where(f["phi"] >= 0.5, f["Y_Product"], 0).T, levels=[0.5], colors="cyan", linewidths=1.0)
        ax.set_aspect("equal"); ax.set_ylabel("$y$")
        ax.text(0.01, 0.92, "$t$ = %.2f" % t, transform=ax.transAxes, va="top", color="k", fontsize=13,
                bbox=dict(fc="white", ec="none", alpha=0.8))
    np.atleast_1d(axs)[-1].set_xlabel("$x$ (half-reaction lengths)")
    fig.suptitle("Detonation From The Nozzle Throat: Pressure, Burnt-Gas Boundary (Cyan)")
    fig.colorbar(im, ax=axs, label="$p/p_0$", shrink=0.8)
    fig.savefig(os.path.join(out, "det_snapshots.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # ---- fronts x-t
    t = A[:, 0]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(A[:, 1], t, "-", color="C0", lw=2, label="Numerical shock")
    ax.plot(A[:, 3], t, "-", color="C0", lw=2)
    ax.plot(A[:, 2], t, "--", color="C3", lw=2, label="Numerical flame ($Y_P$ = 0.5)")
    ax.plot(A[:, 4], t, "--", color="C3", lw=2)
    ax.axvline(XT, color="0.5", lw=1, ls=":"); ax.text(XT + 1, t.max() * 0.97, "throat", color="0.4", fontsize=13)
    ax.set_xlabel("$x$ (half-reaction lengths)"); ax.set_ylabel("$t$")
    ax.set_title("Centreline Wave Positions"); ax.legend(loc="lower left")
    fig.savefig(os.path.join(out, "det_fronts.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # ---- speed relative to the fresh gas vs local CJ
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for col, sign, name in ((1, -1, "upstream"), (3, +1, "downstream")):
        xs = A[:, col]; ok = np.isfinite(xs)
        tt, xx = t[ok], xs[ok]
        if len(xx) < 4:
            continue
        uaf = A[ok, 7 if sign < 0 else 10]; Taf = A[ok, 8 if sign < 0 else 11]   # fresh gas just ahead, same frame
        # speed from a 3-frame least-squares slope, relative to the steady fresh-gas velocity just ahead
        v = np.array([np.polyfit(tt[max(0, i - 1):i + 2], xx[max(0, i - 1):i + 2], 1)[0] for i in range(len(tt))])
        ua, Ta = uaf, Taf
        rel = sign * (v - ua)
        ax.plot(xx, rel, "o-", ms=5, lw=1.5, label="Numerical, %s wave" % name)
        ax.plot(xx, d_cj(Ta), "k--" if sign > 0 else "k:", lw=1.5,
                label="CJ theory, local $T_\\mathrm{fresh}$ (%s)" % name)
    ax.axvline(XT, color="0.5", lw=1, ls=":")
    ax.set_xlabel("shock position $x$"); ax.set_ylabel("speed relative to fresh gas")
    ax.set_title("Wave Speed Against Chapman-Jouguet"); ax.legend(loc="best")
    fig.savefig(os.path.join(out, "det_speed.png"), dpi=150, bbox_inches="tight"); plt.close(fig)
    print("frames", len(frames), "t_end %.3f" % t[-1])
    print("last: shock_up %.2f flame_up %.2f shock_dn %.2f flame_dn %.2f pmax_up %.1f pmax_dn %.1f" % tuple(A[-1, 1:7]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else os.path.join(sys.argv[1], "..", "figs"))
