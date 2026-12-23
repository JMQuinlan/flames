#!/usr/bin/env python3
"""T1-a summary plot: numerical shear viscosity of hllc_elastic vs dx and vs lambda/dx.  [2026-12-16]
  python3 t1a_plot.py <T1a output dir>     (writes t1a_numvisc.png, t1a_numvisc.csv there)"""
import os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_shear_check as c
D = sys.argv[1]
RHO, CL = 1060.0, 1580.0
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
runs = {"A": [f"A_G10k_mu0_N{n}" for n in (16, 32, 64, 128, 256)],
        "B": ["B_G10k_mu0_N32_L32", "A_G10k_mu0_N64", "B_G10k_mu0_N128_L128", "B_G10k_mu0_N256_L256"],
        "C": ["C_godunov_N64", "C_vanleer_N64", "C_weno5_N64"],
        "X": ["A_G10k_mu01_N64", "G0_mu01_N32", "D_G210k_mu0_N128_L256"]}
F = {}
with open(os.path.join(D, "t1a_numvisc.csv"), "w") as fo:
    fo.write("run,N,dx_m,lambda_m,G,mu_phys,mu_eff,mu_num,G_eff,fit_rms\n")
    for k in runs:
        for r in runs[k]:
            f = c.fit(os.path.join(D, r)); F[r] = f
            fo.write(f"{r},{f['N']},{f['dx']:.4g},{f['L']:.4g},{f['G']:.4g},{f['mu']:.4g},{f['mu_eff']:.5g},{f['mu_eff']-f['mu']:.5g},{f['G_eff']:.5g},{f['rms']:.3g}\n")
plt.rcParams.update({"font.size": 14})
fig, ax = plt.subplots(1, 2, figsize=(15, 7.6))
a = ax[0]
dx = np.array([F[r]["dx"] for r in runs["A"]]); mu = np.array([F[r]["mu_eff"] for r in runs["A"]])
xx = np.logspace(np.log10(0.2e-6), np.log10(5e-6), 50)
a.loglog(xx * 1e6, RHO * CL * xx / 2, "-", color="0.35", lw=2, label=r"First-Order Bound $\rho c_l \Delta x/2$")
a.loglog(dx * 1e6, mu, "o-", color=BLUE, ms=8, lw=2, label=r"Numerical, minmod, $\lambda$ = 64 $\mu$m")
for r, col, lab in zip(runs["C"], (ORANGE, AQUA, MAGENTA), ("godunov", "vanleer", "weno5")):
    a.loglog([F[r]["dx"] * 1e6], [F[r]["mu_eff"]], "s", color=col, ms=9, label=f"Numerical, {lab}, $\\lambda$ = 64 $\\mu$m")
a.axhline(0.01, color=YELLOW, lw=2, ls="--", label="Tissue Viscosity at MHz, 0.01 Pa s")
a.set_xlabel(r"$\Delta x$ [$\mu$m]"); a.set_ylabel(r"Effective Shear Viscosity $\mu_{num}$ [Pa s]")
a.set_title("Numerical Shear Viscosity vs Grid Spacing")
a.legend(fontsize=13, loc="upper left", bbox_to_anchor=(0.0, -0.17), ncol=2); a.grid(True, which="major", color="0.9")
b = ax[1]
q = np.array([F[r]["L"] / F[r]["dx"] for r in runs["B"]]); mb = np.array([F[r]["mu_eff"] for r in runs["B"]])
b.loglog(q, mb, "o-", color=BLUE, ms=8, lw=2, label=r"Numerical, minmod, $\Delta x$ = 1 $\mu$m")
b.axhline(RHO * CL * 1e-6 / 2, color="0.35", lw=2, label=r"First-Order Bound $\rho c_l \Delta x/2$")
b.axhline(0.01, color=YELLOW, lw=2, ls="--", label="Tissue Viscosity at MHz, 0.01 Pa s")
p = np.polyfit(np.log(q), np.log(mb), 1)
b.loglog(q, np.exp(np.polyval(p, np.log(q))), ":", color="0.2", lw=1.5, label=f"Fit, slope {p[0]:.2f}")
b.set_xlabel(r"Cells per Shear Wavelength $\lambda/\Delta x$"); b.set_ylabel(r"$\mu_{num}$ [Pa s]")
b.set_title("Numerical Shear Viscosity vs Wave Resolution")
b.legend(fontsize=13, loc="upper right"); b.grid(True, which="major", color="0.9")
fig.tight_layout(); fig.savefig(os.path.join(D, "t1a_numvisc.png"), dpi=150)
for r in F: print(f"{r:24s} dx={F[r]['dx']*1e6:5.2f} L/dx={F[r]['L']/F[r]['dx']:5.0f} mu={F[r]['mu']:.3g} mu_eff={F[r]['mu_eff']:.4g} G_eff={F[r]['G_eff']:.4g}")
print("slope vs lambda/dx", p[0])
