#!/usr/bin/env python3
"""D1-b check [2026-12-16]: driven coated bubble tearing a pre-stretched tissue (3D RADIAL slab).

  python3 tissue_damage_layer.py <png> <label:eps_ult:run_dir> [...]

Per run: R(t) (eta = 0.5 on the axis row), torn extent r_D(t) (outermost d >= 0.5), max strain over the tissue.
Right panel: final d and strain profiles, and the initial pre-stretch eps0(r) = 2 ln lam (Mancia 2019 Eq. 7).
"""
import sys, glob, os
import numpy as np
import yt
yt.funcs.mylog.setLevel(40)
R0, RR = 3.0e-6, 2.5051e-6


def axis(pf):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    dx = (ds.domain_right_edge - ds.domain_left_edge).d / ds.domain_dimensions
    x = (np.arange(ds.domain_dimensions[0]) + 0.5) * dx[0]
    r = np.sqrt(x * x + (0.5 * dx[1]) ** 2 + (0.5 * dx[2]) ** 2)
    g = lambda n: np.array(cg[("boxlib", n)])[:, 0, 0]
    return float(ds.current_time), r, g("eta"), g("damage_d"), g("damage_eps")


def crossing(r, f, lev, last=False):
    idx = np.where((f[:-1] - lev) * (f[1:] - lev) <= 0)[0]
    if len(idx) == 0: return np.nan
    i = idx[-1] if last else idx[0]
    return r[i] + (lev - f[i]) * (r[i + 1] - r[i]) / (f[i + 1] - f[i])


def main():
    png = sys.argv[1]
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, a in enumerate(sys.argv[2:]):
        lab, epsu, run = a.split(":", 2); epsu = float(epsu)
        pfs = sorted(glob.glob(os.path.join(run, "output", "*cell")))
        T, R, RD, EM = [], [], [], []
        for pf in pfs:
            t, r, eta, d, e = axis(pf)
            T.append(t); R.append(crossing(r, eta, 0.5))
            RD.append(crossing(r, d, 0.5, last=True) if d.max() >= 0.5 else np.nan)
            EM.append(e[eta > 0.5].max())
        T, R, RD, EM = map(np.array, (T, R, RD, EM))
        nd = int(np.sum(d >= 0.5))
        print(f"{lab}: eps_ult {epsu}: R/R0 range {np.nanmin(R) / R0:.3f}-{np.nanmax(R) / R0:.3f}, max strain {EM[1:].max():.4f}, "
              f"final torn front r_D/R0 {RD[-1] / R0 if np.isfinite(RD[-1]) else 0:.3f}, torn cells on axis {nd}")
        # kinematic prediction (Mancia 2019 Eq. 7 with the pre-stretch reference R_ref): tissue at r was at r0,
        # r^3 - r0^3 = R^3 - R_ref^3, so eps(r) = (2/3) ln(r^3/(r^3 - R^3 + R_ref^3)) >= eps_ult for r <= r_th:
        Rmx = np.fmax.accumulate(R)
        rth = np.cbrt(np.maximum(Rmx ** 3 - RR ** 3, 0) / (1 - np.exp(-1.5 * epsu)))
        rth = np.where(rth > Rmx, rth, np.nan)
        print(f"   kinematic torn front at the largest R: {rth[-1] / R0 if np.isfinite(rth[-1]) else 0:.3f} R0;  "
              + " ".join(f"t={t*1e6:.1f}:{(rd/R0 if np.isfinite(rd) else 0):.2f}/{(q/R0 if np.isfinite(q) else 0):.2f}" for t, rd, q in zip(T[::2], RD[::2], rth[::2])))
        c = f"C{n}"
        ax[0].plot(T * 1e6, rth / R0, "--", color=c, lw=1, label=f"Kinematic $r_D$ (Mancia 2019) ({lab})")
        ax[0].plot(T * 1e6, R / R0, "-", color=c, lw=1.5, label=f"Numerical $R$ ({lab})")
        ax[0].plot(T * 1e6, RD / R0, "o", color=c, ms=5, mfc="none", label=f"Numerical $r_D$ ({lab})")
        ax[1].plot(r / R0, d, "-", color=c, lw=1.5, label=f"Numerical $d$ ({lab})")
        ax[1].plot(r / R0, e / epsu, "--", color=c, lw=1.2, label=rf"Numerical $\bar\varepsilon/\varepsilon_{{ult}}$ ({lab})")
    rr = np.linspace(R0, 6 * R0, 300)
    lam = rr / np.cbrt(rr ** 3 - R0 ** 3 + RR ** 3)
    ax[1].plot(rr / R0, 2 * np.log(lam) / 0.38, "k:", lw=1.2, label=r"Pre-stretch $\varepsilon_0/0.38$ (Mancia 2019 Eq. 7)")
    ax[0].set_xlabel(r"$t$ ($\mu$s)"); ax[0].set_ylabel(r"$r/R_0$"); ax[0].set_title("Driven Bubble and Torn Front")
    ax[1].set_xlabel(r"$r/R_0$"); ax[1].set_ylabel("Damage, scaled strain"); ax[1].set_title("Final Profiles")
    ax[1].set_xlim(0.5, 4); ax[1].set_ylim(0, 1.3)
    for x in ax: x.legend(fontsize=10); x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(png, dpi=150); print("wrote", png)


if __name__ == "__main__":
    main()
