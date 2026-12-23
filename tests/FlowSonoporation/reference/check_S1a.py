#!/usr/bin/env python3
"""[2026-12-16] S1-a check: sonoporation shear diagnostic vs Stokes' second problem.

  python3 check_S1a.py <run_solid> <run_phase1> N [--out DIR]

Reference: u_t = nu u_yy, u(0,t) = U sin(w t), du/dy = 0 at the top (same as the deck), fine-grid Crank-Nicolson
(incompressible; includes the start-up transient).  Periodic limit: |tau(y)| = sqrt(2) mu U/delta exp(-y/delta).
Checks (a) wall shear time series (target = solid, sharp wall), (b) running max over t >= t_start of every band cell
of the diffuse interface (target = phase1) at its own y, and its time series.
"""
import os, sys, glob, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
import yt
yt.funcs.mylog.setLevel(40)
mu, rho, f, U = 1.0e-3, 1000.0, 1.0e6, 0.1
nu = mu / rho; w = 2 * math.pi * f; T = 1 / f
d = math.sqrt(mu / (math.pi * rho * f)); A0 = math.sqrt(2) * mu * U / d
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13})


def reference(t_end, H, ny=4000, nt=20000):
    y = np.linspace(0, H, ny + 1); h = y[1] - y[0]; dt = t_end / nt; r = nu * dt / h**2
    u = np.zeros(ny + 1); ts = [0.0]; tw = [0.0]; prof = [np.zeros(ny + 1)]
    ab = np.zeros((3, ny)); ab[0, 1:] = -r / 2; ab[1, :] = 1 + r; ab[2, :-1] = -r / 2; ab[1, -1] = 1 + r / 2  # unknowns 1..ny, Neumann top
    for n in range(nt):
        t0, t1 = n * dt, (n + 1) * dt
        rhs = u[1:].copy()
        lap = np.empty(ny); lap[:-1] = u[:-2] - 2 * u[1:-1] + u[2:]; lap[-1] = u[-2] - u[-1]
        rhs += r / 2 * lap
        rhs[0] += r / 2 * U * math.sin(w * t1)
        u[1:] = solve_banded((1, 1), ab, rhs); u[0] = U * math.sin(w * t1)
        ts.append(t1); prof.append(u.copy())
    return y, np.array(ts), np.array(prof)


def tau_of(y, prof, yq):
    du = np.gradient(prof, y, axis=1)
    return np.array([np.interp(yq, y, mu * row) for row in du])


def load_log(run):
    return np.loadtxt(os.path.join(run, "output_sonopor.dat"))


def last_plot(run):
    pfs = sorted(glob.glob(os.path.join(run, "output", "*[0-9]cell")), key=lambda p: int(os.path.basename(p)[:-4]))
    ds = yt.load(pfs[-1]); ds.force_periodicity(); cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    ny = int(ds.domain_dimensions[1]); dy = float(ds.domain_width[1]) / ny
    y = float(ds.domain_left_edge[1]) + (np.arange(ny) + 0.5) * dy
    g = lambda n: np.asarray(cg[("boxlib", n)])[:, :, 0]
    return y, dy, g, ds


def main():
    rs, rp, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.dirname(os.path.abspath(rs))
    t_start = 1.5 * T; t_end = 2.5 * T; H = 10 * d
    yr, ts, prof = reference(t_end, H)
    win = ts >= t_start
    res = {}
    # (a) wall
    Ls = load_log(rs); tl = Ls[:, 1]; sh = Ls[:, 3]
    tw_ref = np.abs(tau_of(yr, prof, 0.0))
    tw_i = np.interp(tl, ts, tw_ref)
    err_ts = np.abs(sh - tw_i).max() / A0
    late = tl >= 0.5 * T; err_late = np.abs(sh[late] - tw_i[late]).max() / A0
    tmax_err = tl[np.argmax(np.abs(sh - tw_i))] / T
    run_max = Ls[-1, 4]; ref_max = tw_ref[win].max()
    res["wall"] = (run_max, ref_max, A0, err_ts)
    print(f"S1-a N={N} WALL (sharp, target solid): running max {run_max:.4f} Pa, reference max {ref_max:.4f} Pa "
          f"({100*(run_max/ref_max-1):+.3f} %), periodic amplitude {A0:.4f} Pa ({100*(run_max/A0-1):+.3f} %); "
          f"time series max |err| {100*err_ts:.3f} % of amplitude (at t f = {tmax_err:.3f}), for t f >= 0.5: {100*err_late:.3f} %")
    # (b) diffuse interface
    y, dy, g, _ds = last_plot(rp)
    smax = g("sonopor_shear_max").mean(axis=0); surf = g("sonopor_surf").mean(axis=0)
    band = surf > 0
    yb = y[band]; sb = smax[band]
    refb = np.array([np.abs(tau_of(yr, prof[win], yy)).max() for yy in yb])
    perb = A0 * np.exp(-yb / d)
    eb = sb / refb - 1
    print(f"S1-a N={N} INTERFACE (diffuse, target phase1), band cells y/delta = {np.round(yb/d,3)}")
    print("   running max [Pa]      ", np.round(sb, 3)); print("   reference max [Pa]    ", np.round(refb, 3))
    print("   periodic amplitude    ", np.round(perb, 3)); print("   error vs reference [%]", np.round(100 * eb, 3))
    Lp = load_log(rp)
    res["iface"] = (yb, sb, refb, perb)
    # plot
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(ts / T, tw_ref, "k-", lw=1.5, label="Exact (Stokes 1851)")
    ax[0].plot(tl[::max(1, len(tl)//400)] / T, sh[::max(1, len(tl)//400)], "o", ms=3, color="C0", label="Numerical")
    ax[0].axhline(A0, color="C3", ls="--", lw=1, label=r"$\sqrt{2}\,\mu U/\delta$")
    ax[0].set_xlabel(r"$t\,f$"); ax[0].set_ylabel(r"Wall Shear $|\tau_w|$ [Pa]"); ax[0].set_title("Wall Shear At The Sharp Wall")
    ax[0].set_ylim(0, 1.32 * A0); ax[0].legend(loc="upper center", ncol=3, fontsize=12, columnspacing=0.8); ax[0].grid(alpha=0.3)
    yy = np.linspace(0, 2.0 * d, 200)
    ax[1].plot(A0 * np.exp(-yy / d), yy / d, "k-", lw=1.5, label="Exact Periodic (Stokes 1851)")
    ax[1].plot(sb, yb / d, "s", ms=8, color="C0", label="Numerical, Interface Band")
    ax[1].plot(run_max, 0.0, "o", ms=9, color="C1", label="Numerical, Sharp Wall")
    ax[1].axhline(0.5, color="gray", ls=":", lw=1)
    ax[1].set_xlabel(r"Running Max $|\tau|$ [Pa]"); ax[1].set_ylabel(r"$y/\delta$"); ax[1].set_title("Shear Amplitude Across The Layer")
    ax[1].legend(loc="upper right"); ax[1].grid(alpha=0.3)
    fig.tight_layout(); pn = os.path.join(out, f"S1a_stokesII_N{N}.png"); fig.savefig(pn, dpi=150); plt.close(fig)
    print("wrote", pn)


if __name__ == "__main__":
    main()
