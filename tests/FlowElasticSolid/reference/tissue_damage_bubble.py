#!/usr/bin/env python3
"""D1-c check [2026-12-16]: damaged extent around a growing bubble vs Mancia et al. 2019 (PMB 64:225001).

  python3 tissue_damage_bubble.py <eps_ult> <png> <label:run_dir> [<label:run_dir> ...]

Reads the axis row of a RADIAL slab (3D: spherical, 2D: cylindrical).  R(t): eta = 0.5 crossing; damage front
r_D(t): outermost radius with d >= 0.5.  Reference, incompressible kinematics:
  spherical   r0^3 = r^3 - R^3 + R0^3,  eps = 2 ln(r/r0),            x_D^3 = (R^3 - R0^3)/(exp(3 eps/2) - 1)
  cylindrical r0^2 = r^2 - R^2 + R0^2,  eps = (2/sqrt3) ln(r/r0),     x_D^2 = (R^2 - R0^2)/(exp(sqrt3 eps) - 1)
(R0 -> 0: x_D/R_max = [exp(3 eps/2) - 1]^(-1/3), Mancia Eq. 11; cylindrical [exp(sqrt3 eps) - 1]^(-1/2).)
"""
import sys, glob, os
import numpy as np
import yt
yt.funcs.mylog.setLevel(40)


def axis(pf):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    dx = (ds.domain_right_edge - ds.domain_left_edge).d / ds.domain_dimensions
    x = (np.arange(ds.domain_dimensions[0]) + 0.5) * dx[0]
    off2 = (0.5 * dx[1]) ** 2 + ((0.5 * dx[2]) ** 2 if ds.dimensionality == 3 else 0.0)
    r = np.sqrt(x * x + off2)
    g = lambda n: np.array(cg[("boxlib", n)])[:, 0, 0] if ds.dimensionality == 3 else np.array(cg[("boxlib", n)])[:, 0, 0]
    return float(ds.current_time), r, g("eta"), g("damage_d"), g("damage_eps"), ds.dimensionality


def crossing(r, f, lev, last=False):
    idx = np.where((f[:-1] - lev) * (f[1:] - lev) <= 0)[0]
    if len(idx) == 0: return np.nan
    i = idx[-1] if last else idx[0]
    return r[i] + (lev - f[i]) * (r[i + 1] - r[i]) / (f[i + 1] - f[i])


def analyse(run, eps):
    pfs = sorted(glob.glob(os.path.join(run, "output", "*cell")))
    T, R, RD = [], [], []
    for pf in pfs:
        t, r, eta, d, e, dim = axis(pf)
        T.append(t); R.append(crossing(r, eta, 0.5)); RD.append(crossing(r, d, 0.5, last=True) if d.max() >= 0.5 else np.nan)
    T, R, RD = map(np.array, (T, R, RD))
    R0 = R[0]
    im = int(np.nanargmax(R))
    t, r, eta, d, e, dim = axis(pfs[im])
    Rm = R[im]
    if dim == 3:
        xD = ((Rm ** 3 - R0 ** 3) / (np.exp(1.5 * eps) - 1)) ** (1 / 3); rD = (xD ** 3 + Rm ** 3 - R0 ** 3) ** (1 / 3)
        mancia = (np.exp(1.5 * eps) - 1) ** (-1 / 3)
        r0 = np.cbrt(np.maximum(r ** 3 - Rm ** 3 + R0 ** 3, 1e-300)); eps_ex = 2 * np.log(r / r0)
        xnum = np.cbrt(RD[im] ** 3 - Rm ** 3 + R0 ** 3)
    else:
        xD = np.sqrt((Rm ** 2 - R0 ** 2) / (np.exp(np.sqrt(3) * eps) - 1)); rD = np.sqrt(xD ** 2 + Rm ** 2 - R0 ** 2)
        mancia = (np.exp(np.sqrt(3) * eps) - 1) ** (-0.5)
        r0 = np.sqrt(np.maximum(r ** 2 - Rm ** 2 + R0 ** 2, 1e-300)); eps_ex = 2 / np.sqrt(3) * np.log(r / r0)
        xnum = np.sqrt(RD[im] ** 2 - Rm ** 2 + R0 ** 2)
    print(f"{run}: dim {dim}, R0 {R0 * 1e6:.3f} um, R_max {Rm * 1e6:.3f} um (R_max/R0 {Rm / R0:.3f}) at t = {T[im] * 1e6:.3f} us")
    print(f"   damage front (deformed) r_D: Numerical {RD[im] * 1e6:.3f} um, theory {rD * 1e6:.3f} um, error {RD[im] / rD - 1:+.2%}")
    print(f"   undeformed x_D/R_max: Numerical {xnum / Rm:.4f}, finite-R0 theory {xD / Rm:.4f}, R0->0 (Mancia Eq. 11) {mancia:.4f}")
    print(f"   final-frame front {RD[-1] * 1e6:.3f} um; dx {(r[-1] - r[-2]) * 1e6:.3f} um")
    return dict(T=T, R=R, RD=RD, im=im, r=r, d=d, e=e, eps_ex=eps_ex, rD=rD, Rm=Rm, R0=R0, dim=dim)


def main():
    eps = float(sys.argv[1]); png = sys.argv[2]
    res = []
    for a in sys.argv[3:]:
        lab, run = a.split(":", 1)
        res.append((lab, analyse(run, eps)))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 14})
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    mk = ["o", "s", "^", "D"]
    for n, (lab, q) in enumerate(res):
        R0 = q["R0"]
        ax[0].plot(q["T"] * 1e6, q["R"] / R0, "-", lw=1.5, label=f"Numerical $R$ ({lab})")
        ax[0].plot(q["T"] * 1e6, q["RD"] / R0, mk[n], ms=5, mfc="none", label=f"Numerical $r_D$ ({lab})")
        ax[1].plot(q["r"] / R0, q["e"], "-", lw=1.5, label=f"Numerical ({lab})")
    q = res[0][1]
    ax[0].axhline(q["rD"] / q["R0"], color="k", ls="--", lw=1, label=r"$r_D$ at $R_{max}$ (Mancia 2019)")
    m = q["r"] > q["Rm"] * 1.02
    ax[1].plot(q["r"][m] / q["R0"], q["eps_ex"][m], "k--", lw=1, label="Incompressible kinematics (Mancia 2019)")
    ax[1].axhline(eps, color="gray", ls=":", lw=1.2, label=r"$\varepsilon_{ult}$")
    ax[1].axvline(q["rD"] / q["R0"], color="k", ls=":", lw=1)
    ax[0].set_xlabel(r"$t$ ($\mu$s)"); ax[0].set_ylabel(r"$r/R_0$"); ax[0].set_title("Bubble Radius and Damage Front")
    ax[1].set_xlabel(r"$r/R_0$"); ax[1].set_ylabel(r"Hencky strain $\bar{\varepsilon}$"); ax[1].set_title(r"Strain at $R_{max}$")
    ax[1].set_xlim(0, 3 * q["rD"] / q["R0"]); ax[1].set_ylim(0, 3 * eps)
    for x in ax: x.legend(fontsize=11); x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(png, dpi=150); print("wrote", png)


if __name__ == "__main__":
    main()
