#!/usr/bin/env python3
"""[2026-12-16] S1-c analysis: driven coated bubble at a wall, amplitude sweep.

  python3 check_S1c.py <out_dir> <nobubble_run> <run_A1> <run_A2> ...   (run names end in _A<amplitude Pa>)

Per run: wall shear max (log), bubble radius from thermo gas_volume (half plane: R = sqrt(2 A_gas / pi)),
eps = (R_max - R0)/R0, Helfield et al. 2016 estimate tau ~ 2 (mu rho)^0.5 (pi f)^1.5 eps R0, Helfield threshold for
N = 10 cycles (8 us at 1.25 MHz, Fan et al. 2012), areal strain dA/A = mu G R_cell / K_A (Marmottant 2003).
Incident amplitude at the wall from the bubble-free run (pressure range at the wall / 2 over the last two cycles).
"""
import os, sys, re, math
import numpy as np
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12})
mu, rho, f, R0 = 1.0e-3, 1000.0, 1.25e6, 2.0e-6; T = 1 / f
tau_th = lambda N: 37.4e3 * N ** -0.47 * (f * 1e-6) ** 1.195


AMP = {}   # run path -> drive amplitude, from "path:amp" arguments


def amp_of(run):
    if run in AMP: return AMP[run]
    return float(re.search(r"_A([0-9.eE+-]+)", os.path.basename(os.path.normpath(run))).group(1))


def far_wall_range(run):
    """running min / max of the wall pressure at the far corner x = Lx (sonopor_tn_max / tn_min, level 0)"""
    try:
        import yt
        yt.funcs.mylog.setLevel(40)
        pfs = sorted(glob.glob(os.path.join(run, "output", "*[0-9]cell")), key=lambda p: int(os.path.basename(p)[:-4]))
        ds = yt.load(pfs[-1]); ds.force_periodicity(); cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        tmx = np.asarray(cg[("boxlib", "sonopor_tn_max")])[:, 0, 0]; tmn = np.asarray(cg[("boxlib", "sonopor_tn_min")])[:, 0, 0]
        return -tmx[-1], -tmn[-1]
    except Exception as e:
        return float("nan"), float("nan")


def x_t(run):
    L = np.loadtxt(os.path.join(run, "output_sonopor.dat")); return f"{L[-1, 1] / T:.2f} cycles"


def main():
    out, nob, runs = sys.argv[1], sys.argv[2], []
    for a in sys.argv[3:]:
        r, _, amp = a.partition(":"); runs.append(r)
        if amp: AMP[r] = float(amp)
    L0 = np.loadtxt(os.path.join(nob, "output_sonopor.dat")); t0 = L0[:, 1]; w0 = t0 >= t0[-1] - 2 * T
    gain = (L0[w0, 5].max() - L0[w0, 6].min()) / 2 / amp_of(nob)   # (tn_max - tn_min)/2 = pressure amplitude at the wall
    print(f"bubble-free run: wall pressure amplitude / drive_amp = {gain:.4f}; Helfield threshold N=10: {tau_th(10)/1e3:.2f} kPa, "
          f"N=4: {tau_th(4)/1e3:.2f} kPa")
    rows = []
    # common time window: every run covers [0, tw] (runs stopped at the 30-min budget end early)
    tw = min(np.loadtxt(os.path.join(r, "output_sonopor.dat"))[-1, 1] for r in runs)
    print(f"common window t <= {tw*1e6:.3f} us = {tw/T:.3f} cycles")
    for r in sorted(runs, key=amp_of):
        A = amp_of(r); L = np.loadtxt(os.path.join(r, "output_sonopor.dat")); t = L[:, 1]
        th = np.genfromtxt(os.path.join(r, "output", "thermo.dat"), names=True)
        R = np.sqrt(2 * th["gas_volume"] / math.pi); c1 = th["time"] <= tw * 1.0001
        eps = (R[c1].max() - R0) / R0; epsm = (R0 - R[c1].min()) / R0          # common window
        smax = L[t <= tw * 1.0001, 3].max(); smax_all = L[:, 4].max(); tau_H = 2 * math.sqrt(mu * rho) * (math.pi * f) ** 1.5 * eps * R0
        pmin_wall = -L[:, 5].max()                                     # lowest wall pressure (clip at p ~ 0)
        pf_lo, pf_hi = far_wall_range(r)
        ex = np.where(L[:, 15] > 0)[0]; t_ex = t[ex[0]] if len(ex) else float("nan")
        ah = L[:, 8].max(); exa = np.where(L[:, 16] > 0)[0]; t_exa = t[exa[0]] if len(exa) else float("nan")
        # cycle-by-cycle maxima of the wall shear (is the running max converged?)
        cyc = [L[(t > k * T) & (t <= (k + 1) * T), 3].max() for k in range(int(round(t[-1] / T))) if ((t > k * T) & (t <= (k + 1) * T)).any()]
        rows.append((A, A * gain, eps, epsm, smax, tau_H, t_ex, ah, t_exa, cyc, t, L[:, 3], th["time"], R, smax_all, t[-1]))
        print(f"A = {A/1e6:.3f} MPa (at wall {A*gain/1e6:.3f}): R_max/R0 = {1+eps:.4f}, R_min/R0 = {1-epsm:.4f}; max wall shear (window) {smax/1e3:.3f} kPa (whole run, {x_t(r)}: {L[:, 4].max()/1e3:.3f}), "
              f"Helfield estimate {tau_H/1e3:.3f} kPa (ratio {smax/tau_H if tau_H > 0 else float('nan'):.2f}); "
              f"shear >= {tau_th(10)/1e3:.1f} kPa first at t = {t_ex*1e6:.3f} us; max dA/A_hyd {ah:.4f} (>= 0.03 first at {t_exa*1e6:.3f} us); min wall p {pmin_wall/1e3:.1f} kPa; far-corner wall p range [{pf_lo/1e3:.1f}, {pf_hi/1e3:.1f}] kPa")
        print("    per-cycle max wall shear [kPa]:", np.round(np.array(cyc) / 1e3, 3))
    A = np.array([x[0] for x in rows]); S = np.array([x[4] for x in rows]); H = np.array([x[5] for x in rows])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
    ax[0].plot(A / 1e6, S / 1e3, "o-", color="C0", ms=8, label="Numerical, Common Window")
    two = [x for x in rows if x[15] > 1.5 * T]   # runs that reached two cycles
    if two: ax[0].plot([x[0] / 1e6 for x in two], [x[14] / 1e3 for x in two], "^", color="C1", ms=9, label="Numerical, Cycles 1-2")
    ax[0].plot(A / 1e6, H / 1e3, "s--", color="C2", ms=7, label=r"$2(\mu\rho)^{1/2}(\pi f)^{3/2}\varepsilon R_0$ (Helfield 2016)")
    ax[0].axhline(tau_th(10) / 1e3, color="C3", ls=":", lw=2, label="Threshold, N = 10 (Helfield 2016)")
    ax[0].axvline(0.17, color="k", ls="-.", lw=1.2, label="0.17 MPa (Fan 2012)")
    ax[0].set_xlabel("NSCBC Drive Amplitude [MPa]"); ax[0].set_ylabel("Wall Shear Stress [kPa]")
    ax[0].set_title("Wall Shear Under A Coated Bubble"); ax[0].legend(loc="upper left"); ax[0].grid(alpha=0.3)
    for k, x in enumerate(rows):
        ax[1].plot(x[10] * 1e6, x[11] / 1e3, "-", color=f"C{k}", lw=1.2, label=f"Numerical, {x[0]/1e6:.2f} MPa")
    ax[1].axhline(tau_th(10) / 1e3, color="C3", ls=":", lw=2, label="Threshold (Helfield 2016)")
    ax[1].set_xlabel(r"Time [$\mu$s]"); ax[1].set_ylabel("Max Wall Shear [kPa]"); ax[1].set_title("Wall Shear History")
    ax[1].legend(loc="upper left", fontsize=11); ax[1].grid(alpha=0.3)
    fig.tight_layout(); pn = os.path.join(out, "S1c_sweep.png"); fig.savefig(pn, dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for k, x in enumerate(rows): ax.plot(x[12] * 1e6, x[13] / R0, "-", color=f"C{k}", label=f"Numerical, {x[0]/1e6:.2f} MPa")
    ax.set_xlabel(r"Time [$\mu$s]"); ax.set_ylabel(r"$R/R_0$"); ax.set_title("Bubble Radius (Area Equivalent)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); pn2 = os.path.join(out, "S1c_radius.png"); fig.savefig(pn2, dpi=150); plt.close(fig)
    print("wrote", pn, pn2)


if __name__ == "__main__":
    main()
