#!/usr/bin/env python3
"""T1-b: acoustic pulse through a water | tissue interface (tests/FlowTissue/input_T1b_WaterTissuePulse). [2026-12-16]

  python3 t1b_pulse_check.py <run_dir> [...] [--png out.png] [--csv out.csv]

At the last plotfile the reflected pulse is in x < xi, the transmitted one in x > xi.  With I = int p' dx of
the initial pulse:  R_num = int_{x<xi} p' dx / I,   T_num = int_{x>xi} p' dx / I * c_w / c_t.
Exact (linear acoustics): R = (Z_t - Z_w)/(Z_t + Z_w), T = 2 Z_t/(Z_t + Z_w), Z = rho c_l, c_l^2 = c^2 + 4G/(3 rho).
"""
import os, sys, glob, re
import numpy as np
import yt
yt.funcs.mylog.setLevel(40)
P0, XI = 1.0e5, 2.0e-3
RW, CW, RT = 1000.0, 1480.0, 1060.0
GT, PIT = 4.4, 6.0135e8


def profile(pf):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    n = ds.domain_dimensions[0]
    x0, x1 = float(ds.domain_left_edge[0]), float(ds.domain_right_edge[0])
    x = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    p = np.asarray(cg[("boxlib", "pressure")]).mean(axis=1)[:, 0]
    return float(ds.current_time), x, p - P0


def analyse(d):
    pfs = sorted(glob.glob(os.path.join(d, "plt", "*cell")), key=lambda f: int(os.path.basename(f)[:-4]))
    t0, x, p0 = profile(pfs[0])
    t1, x, p1 = profile(pfs[-1])
    dx = x[1] - x[0]
    m = re.search(r"elastic\.mu0=(\S+)", open(os.path.join(d, "log")).read())
    G = float(m.group(1)) if m else 5.0e3
    ct = np.sqrt(GT * (P0 + PIT) / RT + 4.0 * G / (3.0 * RT))
    Zw, Zt = RW * CW, RT * ct
    R, T = (Zt - Zw) / (Zt + Zw), 2 * Zt / (Zt + Zw)
    # the tissue sits ~70 Pa below p_inf from step 1 on, more in the interface band (IC round-off of the stiff EOS,
    # ~1e-7 of its energy; G = 0 too) and stays there: subtract that static profile, from the frame before the pulse
    # arrives (pfs[1], t = 0.1 us), on the tissue side
    tb, xb, pb = profile(pfs[1])
    p1 = p1 - np.where(x > XI - 5.0e-5, pb, 0.0)
    I = p0.sum() * dx
    Rn = p1[x < XI].sum() * dx / I
    Tn = p1[x > XI].sum() * dx / I * CW / ct
    return dict(d=d, G=G, n=len(x), R=R, T=T, Rn=Rn, Tn=Tn, x=x, p0=p0, p1=p1, t1=t1)


if __name__ == "__main__":
    dirs = [a for a in sys.argv[1:] if not a.startswith("--") and os.path.isdir(a)]
    out = [analyse(d) for d in dirs]
    for o in out:
        print(f"{os.path.basename(o['d']):16s} N={o['n']} G={o['G']:.3g}  R={o['Rn']:.5f} (exact {o['R']:.5f}, {100*(o['Rn']/o['R']-1):+.2f}%)"
              f"  T={o['Tn']:.5f} (exact {o['T']:.5f}, {100*(o['Tn']/o['T']-1):+.3f}%)")
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w") as fo:
            fo.write("run,N,G,R_num,R_exact,R_err_pct,T_num,T_exact,T_err_pct\n")
            for o in out:
                fo.write(f"{os.path.basename(o['d'])},{o['n']},{o['G']:.4g},{o['Rn']:.6f},{o['R']:.6f},{100*(o['Rn']/o['R']-1):.3f},"
                         f"{o['Tn']:.6f},{o['T']:.6f},{100*(o['Tn']/o['T']-1):.4f}\n")
    if "--png" in sys.argv:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 14})
        fig, ax = plt.subplots(figsize=(10, 5.2))
        o = out[0]
        ax.plot(o["x"] * 1e3, o["p0"] / 1e3, color="0.6", lw=1.5, label="Initial Pulse")
        sty = ["-", "--", ":", "-."]
        for i, o in enumerate(out):
            ax.plot(o["x"] * 1e3, o["p1"] / 1e3, sty[i % 4], lw=2, label=f"Numerical, G = {o['G']/1e3:g} kPa")
        o = out[0]
        # exact linear-acoustics profiles at t1: incident Gaussian (x0 = 1 mm, w = 50 um) reflected / transmitted
        A, x0, w = 1.0e4, 1.0e-3, 5.0e-5
        ct = np.sqrt(GT * (P0 + PIT) / RT + 4.0 * o["G"] / (3.0 * RT))
        ta = (XI - x0) / CW; s = o["t1"] - ta
        xr, xt = XI - CW * s, XI + ct * s
        X = o["x"]
        ex = np.where(X < XI, o["R"] * A * np.exp(-((X - xr) / w) ** 2), o["T"] * A * np.exp(-((X - xt) / (w * ct / CW)) ** 2))
        ax.plot(X * 1e3, ex / 1e3, color="k", lw=1.2, ls=(0, (4, 2)), label=f"Linear Acoustics (R = {o['R']:.4f}, T = {o['T']:.4f})")
        ax.axvline(XI * 1e3, color="0.3", lw=1)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("Acoustic Pressure p' [kPa]")
        ax.set_title(f"Water | Tissue Acoustic Pulse at t = {o['t1']*1e6:.2f} us")
        ax.legend(fontsize=13, loc="upper left")
        fig.tight_layout(); fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=150)
