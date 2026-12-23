#!/usr/bin/env python3
"""[2026-12-16] S1-b check: kinematic areal strain dA/A of a uniformly pre-stretched elastic disc (t = 0 plot file).

  python3 check_S1b.py <run> a b g c [--label NAME] [--out DIR]

Cobasis e = [[a, -g, 0], [0, b, 0], [0, 0, c]] = F^-1, J = 1/(a b c).  Exact da/dA = J/|F^T n| (Nanson) with n the
geometric outward normal of the disc (centre 0.5, 0.5); also with the numerical normal grad(eta) to separate the
normal-estimation error from the stretch formula.
"""
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yt
yt.funcs.mylog.setLevel(40)
plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 13})


def main():
    run = sys.argv[1]; a, b, g, c = map(float, sys.argv[2:6])
    lab = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else os.path.basename(os.path.normpath(run))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.dirname(os.path.abspath(run))
    e = np.array([[a, -g, 0], [0, b, 0], [0, 0, c]]); F = np.linalg.inv(e); J = np.linalg.det(F)
    pf = sorted(glob.glob(os.path.join(run, "output", "*[0-9]cell")))[0]
    ds = yt.load(pf); cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
    nx, ny = int(ds.domain_dimensions[0]), int(ds.domain_dimensions[1]); dx = 1.0 / nx
    G = lambda n: np.asarray(cg[("boxlib", n)])[:, :, 0]
    x = (np.arange(nx) + 0.5) * dx; X, Y = np.meshgrid(x, x, indexing="ij")
    fld = sys.argv[sys.argv.index("--field") + 1] if "--field" in sys.argv else "eta"   # target fraction (Y_tissue: species)
    daa = G("sonopor_dAA_kin"); fl = np.rint(G("sonopor_flag")).astype(int); eta = G(fld)
    m = (fl & 16) > 0
    th = np.arctan2(Y - 0.5, X - 0.5)
    ng = np.stack([np.cos(th), np.sin(th), 0 * th], -1)
    cx = np.roll(eta, -1, 0) - np.roll(eta, 1, 0); cy = np.roll(eta, -1, 1) - np.roll(eta, 1, 1)
    gx = np.roll(cx, 1, 1) + 2 * cx + np.roll(cx, -1, 1); gy = np.roll(cy, 1, 0) + 2 * cy + np.roll(cy, -1, 0)   # sonopor.normal = 1
    gn = np.sqrt(gx**2 + gy**2) + 1e-300; nn = np.stack([gx / gn, gy / gn, 0 * gx], -1)
    ex = lambda n: J / np.linalg.norm(np.einsum("ji,...j->...i", F, n), axis=-1) - 1.0
    eg, en = ex(ng), ex(nn)
    # exact extremes over all normals in the plane
    tt = np.linspace(-np.pi, np.pi, 3601); ec = ex(np.stack([np.cos(tt), np.sin(tt), 0 * tt], -1))
    err_g = np.abs(daa[m] - eg[m]).max(); err_n = np.abs(daa[m] - en[m]).max()
    print(f"S1-b {lab}: a={a} b={b} g={g} c={c}  J={J:.6f}  {m.sum()} band cells (f >= kin_fmin)")
    print(f"  dA/A exact range over normals [{ec.min():+.6f}, {ec.max():+.6f}];  diagnosed range [{daa[m].min():+.6f}, {daa[m].max():+.6f}]")
    print(f"  max |err| vs exact with geometric normal {err_g:.2e} ({100*err_g/max(np.abs(ec).max(),1e-12):.2f} % of max |dA/A|); "
          f"with the numerical normal {err_n:.2e}")
    print(f"  max dA/A: diagnosed {daa[m].max():.6f} vs exact {ec.max():.6f} ({100*(daa[m].max()/ec.max()-1) if ec.max()!=0 else 0:+.3f} %)")
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    ax.plot(np.degrees(tt), ec, "k-", lw=1.5, label="Exact (Nanson)")
    ax.plot(np.degrees(th[m]), daa[m], "o", ms=4, color="C0", label="Numerical")
    ax.axhline(0.03, color="C3", ls="--", lw=1, label="Lysis 0.03 (Marmottant 2003)")
    ax.set_xlabel(r"Normal Angle $\theta$ [deg]"); ax.set_ylabel(r"Areal Strain $\Delta A/A$")
    ax.set_title(f"Kinematic Areal Strain, Case {lab}"); ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=12, columnspacing=0.8)
    fig.tight_layout(); pn = os.path.join(out, f"S1b_{lab}.png"); fig.savefig(pn, dpi=150); plt.close(fig)
    print("  wrote", pn)


if __name__ == "__main__":
    main()
