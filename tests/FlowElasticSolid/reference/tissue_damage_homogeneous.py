#!/usr/bin/env python3
"""D1-a check [2026-12-16]: strain-threshold damage under a homogeneous pre-stretch.

  python3 tissue_damage_homogeneous.py <sweep dir> [png]

Each run dir holds `params` (kind f energy_mode l1 l2 l3 g) and output/NNNNNcell.
Reference: F = [[l1, g, 0], [0, l2, 0], [0, 0, l3]], Bbar = B/det(B)^(1/3), h = (1/2) ln Bbar,
eps_eq = sqrt(2/3 h:h).  d must be 1 after the first step iff eps_eq >= 0.38.
Energy: sum rho E unchanged (mode 0) or reduced by W (mode 1); pressure rise vs (gamma - 1) W (mode 0).
"""
import sys, glob, os
import numpy as np
import yt
yt.funcs.mylog.setLevel(40)
EPSF, MU, GAM = 0.38, 1800.0, 4.4


def exact(l1, l2, l3, g):
    F = np.array([[l1, g, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l3]])
    B = F @ F.T
    Bb = B / np.linalg.det(B) ** (1 / 3)
    w = np.linalg.eigvalsh(Bb)
    h = 0.5 * np.log(w)
    eps = np.sqrt(2 / 3 * np.sum((h - h.mean()) ** 2))
    Gt = np.linalg.inv(Bb)
    W = MU / 4 * np.trace((Gt - np.eye(3)) @ (Gt - np.eye(3)))
    return eps, np.sqrt(w.max()), W


def field(pf, names):
    ds = yt.load(pf)
    cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    return {n: np.array(cg[("boxlib", n)]) for n in names}


def main():
    top = sys.argv[1]
    rows = []
    for r in sorted(glob.glob(os.path.join(top, "*_E*"))):
        kind, f, em, l1, l2, l3, g = open(os.path.join(r, "params")).read().split()
        f, em, l1, l2, l3, g = float(f), int(em), float(l1), float(l2), float(l3), float(g)
        eps_x, lam_x, W_x = exact(l1, l2, l3, g)
        pfs = sorted(glob.glob(os.path.join(r, "output", "*cell")))
        nm = ["damage_d", "damage_eps", "damage_lmax", "energy_per_vol", "pressure", "elastic_W"]
        a = field(pfs[1], nm)      # after step 1 (pfs[0]: t = 0, before the first update)
        b = field(pfs[-1], nm)
        # step-0 energy: rho E at t = 0 (pfs[0]) carries W of the pre-strain
        z = field(pfs[0], ["energy_per_vol", "pressure"])
        flip = a["damage_d"].mean()
        dE = (b["energy_per_vol"].mean() - z["energy_per_vol"].mean())
        dp = b["pressure"].mean() - z["pressure"].mean()
        rows.append((kind, f, em, eps_x, a["damage_eps"].mean(), lam_x, a["damage_lmax"].mean(), flip, W_x, dE, dp))
    print(f"{'kind':6s} {'f':>6s} {'E':>2s} {'eps_exact':>10s} {'eps_num':>10s} {'relerr':>9s} {'lam_ex':>8s} {'lam_num':>8s}"
          f" {'d':>4s} {'expect':>6s} {'W':>8s} {'d(rhoE)':>10s} {'dp':>9s} {'(g-1)W':>9s}")
    ok = True
    for (kind, f, em, ex, en, lx, ln, d, W, dE, dp) in rows:
        exp_d = 1.0 if ex >= EPSF else 0.0
        ok &= (abs(d - exp_d) < 1e-12) and abs(en / ex - 1) < 1e-6
        print(f"{kind:6s} {f:6.3f} {em:2d} {ex:10.6f} {en:10.6f} {en / ex - 1:9.1e} {lx:8.5f} {ln:8.5f} {d:4.1f} {exp_d:6.1f}"
              f" {W:8.2f} {dE:10.3e} {dp:9.2f} {(GAM - 1) * W * exp_d * (1 - em):9.2f}")
    print("PASS" if ok else "FAIL")
    if len(sys.argv) > 2:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 14})
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
        for kind, mk in (("uni", "o"), ("shear", "s")):
            R = [x for x in rows if x[0] == kind and x[2] == 0]
            ax[0].plot([x[3] for x in R], [x[4] for x in R], mk, ms=9, mfc="none", label=f"Numerical ({'uniaxial' if kind == 'uni' else 'simple shear'})")
            ax[1].plot([x[3] / EPSF for x in R], [x[7] for x in R], mk, ms=9, mfc="none", label=f"Numerical ({'uniaxial' if kind == 'uni' else 'simple shear'})")
        xs = np.linspace(0.37, 0.39, 2)
        ax[0].plot(xs, xs, "k-", lw=1, label="Closed form")
        ax[0].set_xlabel(r"Exact $\bar{\varepsilon}$ (Hencky, von Mises)"); ax[0].set_ylabel(r"Computed $\bar{\varepsilon}$")
        ax[0].set_title("Strain Measure vs Closed Form")
        xx = np.linspace(0.985, 1.015, 200)
        ax[1].plot(xx, (xx >= 1).astype(float), "k-", lw=1, label=r"Criterion $\bar{\varepsilon} \geq \varepsilon_{ult}$ (Mancia 2019)")
        ax[1].set_xlabel(r"$\bar{\varepsilon}/\varepsilon_{ult}$"); ax[1].set_ylabel("Damage $d$ after one step")
        ax[1].set_title("Damage Flip at the Threshold")
        for x in ax: x.legend(fontsize=12); x.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(sys.argv[2], dpi=150)
        print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
