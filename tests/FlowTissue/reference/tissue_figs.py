#!/usr/bin/env python3
"""[2026-12-23] Dissertation figures for the tissue elastic solid (elastic.law = 1, neo-Hookean Kelvin-Voigt).

  python3 tissue_figs.py <validation_root> <out_dir>
    <validation_root>/T1a/NH_muscl2_N{32,64,128}, NH_weno5_N64, NH_muscl2_N64_mu01   standing shear wave
    <validation_root>/T1c/NH_G{0,1e4,5e4,2.1e5}                                       small-amplitude ringing
    <validation_root>/T4/{G0,law1_G*,law0_G*}                                         large-amplitude growth
    <validation_root>/T4/dmg_law1_G1e4_eps*                                           damage front
Conventions: reference = solid black line, Numerical = thin red line with open circles; Title Case axis labels.
"""
import os, sys, glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t1a_shear_check as t1a
import t1c_bubble_check as t1c
import t4_bubble_large_check as t4
import rp_tissue as rp

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14, "legend.fontsize": 12,
                     "xtick.labelsize": 13, "ytick.labelsize": 13})
RED = "#C0392B"
NUM = dict(color=RED, lw=0.9, marker="o", mfc="none", ms=4.5, mew=0.9)
NUM2 = dict(color="#1F5FA8", lw=0.9, marker="s", mfc="none", ms=4.5, mew=0.9)
EX = dict(color="k", lw=1.6)
EX2 = dict(color="k", lw=1.4, ls="--")


def every(n, k=30):
    return max(1, n // k)


def fig_shear(root, out):
    runs = [("NH_muscl2_N32", 32), ("NH_muscl2_N64", 64), ("NH_muscl2_N128", 128)]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.6))
    shades = ["#F1948A", "#E74C3C", "#922B21"]
    for (tag, n), c in zip(runs, shades):
        r = t1a.fit(os.path.join(root, "T1a", tag))
        ax[0].plot(r["t"] * 1e6, r["a"] / r["a"][0], color=c, lw=0.9, marker="o", mfc="none", ms=4, mew=0.8,
                   markevery=every(len(r["t"])), label=f"Numerical, $L/\\Delta x$ = {n}")
    k = 2 * np.pi / r["L"]; t = np.linspace(0, r["t"][-1], 800)
    ax[0].plot(t * 1e6, np.cos(np.sqrt(1e4 / 1060.0) * k * t), label="Exact", **EX)
    ax[0].set_xlabel(r"Time $t$ [$\mu$s]"); ax[0].set_ylabel(r"Mode Amplitude $a/a_0$")
    ax[0].set_title("Standing Shear Wave, MUSCL2")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=11, frameon=False)
    dx, mn = [], []
    for tag, n in runs:
        r = t1a.fit(os.path.join(root, "T1a", tag)); dx.append(r["dx"] * 1e6); mn.append(r["mu_eff"])
    ax[1].loglog(dx, mn, label="Numerical, MUSCL2", **NUM)
    r = t1a.fit(os.path.join(root, "T1a", "NH_weno5_N64"))
    ax[1].loglog([r["dx"] * 1e6], [r["mu_eff"]], label="Numerical, WENO5", **NUM2)
    ax[1].axhline(1e-3, label=r"Water Viscosity $10^{-3}$ Pa s", **EX2)
    ax[1].set_xlabel(r"Cell Size $\Delta x$ [$\mu$m]"); ax[1].set_ylabel(r"Numerical Shear Viscosity [Pa s]")
    ax[1].set_title("Numerical Shear Dissipation"); ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=11, frameon=False)
    ax[1].set_xticks([0.5, 1.0, 2.0]); ax[1].set_xticklabels(["0.5", "1", "2"]); ax[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout(); fig.savefig(os.path.join(out, "tissue_shear_wave.png"), dpi=300); plt.close(fig)


def _km(G, law, tend, Rt0=None):
    return rp.run(R0=t4.R0, f=1e6, pa=0.0, ncyc=0, medium=dict(G=G, mu=0.0), law=law if G > 0 else "none", kappa=t4.KAP,
                  p0=t4.P0, sigma=0.0, pv=0.0, rho=t4.RHO, c=t4.C, pb0=1e6, tend=tend, nout=1500, Rt0=Rt0)


def _series(root, sub, tag):
    d = os.path.join(root, sub, tag)
    if not os.path.isdir(d) or not glob.glob(os.path.join(d, "plt", "*cell")): return None
    T = t4.series(d) if sub == "T4" else t1c.radius_series(d)
    jump = np.where(np.abs(np.diff(T[:, 1])) > 0.1 * t4.R0)[0]     # Favrie law: tension-cavitated trace gas -> cut there
    return T[:jump[0] + 1] if len(jump) else T


NUM3 = dict(color="#F1948A", lw=0.9, marker="^", mfc="none", ms=4.5, mew=0.9)


def fig_ring(root, out):
    Gs = [0.0, 1e4, 5e4, 2.1e5]
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
    for G, ax in zip(Gs, axs.flat):
        tag = {0.0: "NH_G0", 1e4: "NH_G1e4", 5e4: "NH_G5e4", 2.1e5: "NH_G2.1e5"}[G]
        w0, _, xi = t1c.confined(G, 0.0, 400e-6)       # linear theory of the bubble in a rigid sphere of radius 400 um
        tk = np.linspace(0, 2.5e-6, 1500); Rk = t1c.R0 * (1 + xi * (1 - np.cos(w0 * tk)))
        ax.plot(tk * 1e6, Rk / t1c.R0, label="Exact", **EX)
        for suf, sty, nm in (("_weno5", NUM, "Numerical, WENO5"), ("", NUM3, "Numerical, MUSCL2")):
            T = _series(root, "T1c", tag + suf)
            if T is None: continue
            k = T[:, 0] <= 2.5e-6
            ax.plot(T[k, 0] * 1e6, T[k, 1] / t1c.R0, markevery=every(k.sum()), label=nm, **sty)
        ax.set_title(f"G = {G/1e3:g} kPa" if G > 0 else "G = 0 (Liquid)"); ax.grid(True, alpha=0.3)
    for ax in axs[1]: ax.set_xlabel(r"Time $t$ [$\mu$s]")
    for ax in axs[:, 0]: ax.set_ylabel(r"Bubble Radius $R/R_0$")
    h, l = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Bubble Ringing in Neo-Hookean Tissue, $p_b/p_\\infty$ = 1.05, $R_0/\\Delta x$ = 10", fontsize=15)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(os.path.join(out, "tissue_bubble_ringing.png"), dpi=300); plt.close(fig)


def fig_large(root, out):
    fig, axs = plt.subplots(1, 2, figsize=(13.0, 5.4))
    ax = axs[0]
    ok = _km(1e4, "neoHooke", 2.5e-6); of = _km(1e4, "favrie", 2.5e-6); o0 = _km(0.0, "none", 2.5e-6)
    ax.plot(ok["t"] * 1e6, ok["R"] / t4.R0, label="Keller--Miksis, Neo-Hookean", **EX)
    ax.plot(of["t"] * 1e6, of["R"] / t4.R0, label="Keller--Miksis, Favrie (2009)", **EX2)
    ax.plot(o0["t"] * 1e6, o0["R"] / t4.R0, color="0.55", lw=1.2, ls=":", label="Keller--Miksis, G = 0")
    for tag, sty, nm in (("law1_G1e4_weno5", NUM, "Numerical, Neo-Hookean"), ("law0_G1e4_weno5", NUM2, "Numerical, Favrie (2009)")):
        T = _series(root, "T4", tag)
        if T is not None: ax.plot(T[:, 0] * 1e6, T[:, 1] / t4.R0, markevery=every(len(T)), label=nm, **sty)
    ax.set_title("Bubble Growth, G = 10 kPa, WENO5"); ax.set_xlabel(r"Time $t$ [$\mu$s]"); ax.set_ylabel(r"Bubble Radius $R/R_0$")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=10.5)
    ax = axs[1]
    for tag, sty, nm, tmax in (("law1_G1e4_weno5", NUM, r"WENO5, $R_0/\Delta x$ = 10", 2.5e-6),
                               ("law1_G1e4", NUM3, r"MUSCL2, $R_0/\Delta x$ = 10", 2.5e-6),
                               ("law1_G1e4_dx05", NUM2, r"MUSCL2, $R_0/\Delta x$ = 20", 1.0e-6)):
        T = _series(root, "T4", tag)
        if T is None: continue
        k = T[:, 0] <= tmax; Rk = np.interp(T[k, 0], ok["t"], ok["R"])
        ax.plot(T[k, 0] * 1e6, 100 * (T[k, 1] / Rk - 1), markevery=every(k.sum()), label=f"Numerical, {nm}", **sty)
    ax.axhline(0.0, **EX)
    ax.set_title("Radius Error Against Keller--Miksis, Neo-Hookean"); ax.set_xlabel(r"Time $t$ [$\mu$s]")
    ax.set_ylabel(r"Radius Error [%]"); ax.grid(True, alpha=0.3); ax.legend(loc="lower left", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tissue_bubble_large.png"), dpi=300); plt.close(fig)


def fig_shell(root, out):
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for G, sty, ls in ((1e4, NUM, "-"),):
        o = _km(G, "neoHooke", 2.5e-6, Rt0=20e-6)
        ax.plot(o["t"] * 1e6, o["R"] / t4.R0, color="k", lw=1.5, ls=ls, label=f"Keller--Miksis, G = {G/1e3:g} kPa")
        for suf, st, nm in (("_weno5", sty, "WENO5"), ("", NUM3, "MUSCL2")):
            T = _series(root, "T4", f"shellB_law1_G{G:.0e}".replace("+0", "") + suf)
            if T is None or (suf == "" and G == 5e4): continue
            ax.plot(T[:, 0] * 1e6, T[:, 1] / t4.R0, markevery=every(len(T)), label=f"Numerical, {nm}, G = {G/1e3:g} kPa", **st)
    ax.set_title(r"Bubble in a Water Shell ($r_t = 2R_0$) in Tissue, G = 10 kPa"); ax.set_xlabel(r"Time $t$ [$\mu$s]")
    ax.set_ylabel(r"Bubble Radius $R/R_0$"); ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tissue_bubble_shell.png"), dpi=300); plt.close(fig)


def fig_damage(root, out):
    ds = sorted(glob.glob(os.path.join(root, "T4", "dmg_law1_G1e4_eps*")))
    if not ds: return
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    marks = [NUM, NUM2]
    for d, sty in zip(ds, marks):
        eps = float(re.findall(r"eps([0-9.]+)", d)[0])
        T = t4.series(d, want_dmg=True); t, R, rD = T[:, 0], T[:, 1], T[:, 2]
        r0D = np.cbrt(np.maximum(rD ** 3 - R ** 3 + t4.R0 ** 3, 0.0)) * (rD > 0)
        Rmax = np.maximum.accumulate(R)
        ex = np.cbrt(np.maximum(Rmax ** 3 - t4.R0 ** 3, 0.0) / (np.exp(1.5 * eps) - 1.0))
        ex = np.where(ex >= t4.R0, ex, np.nan)          # a front exists once it lies outside the bubble
        k = rD > 0
        ax.plot(t[k] * 1e6, r0D[k] / t4.R0, markevery=every(k.sum()), label=f"Numerical, $\\varepsilon_u$ = {eps:g}", **sty)
        ax.plot(t * 1e6, ex / t4.R0, color="k", lw=1.5, ls="-" if sty is NUM else "--",
                label=f"Exact, $\\varepsilon_u$ = {eps:g}")
    ax.set_xlabel(r"Time $t$ [$\mu$s]"); ax.set_ylabel(r"Damage Front (Reference) $r_{0,D}/R_0$")
    ax.set_title("Damage Front Around a Growing Bubble, G = 10 kPa"); ax.grid(True, alpha=0.3); ax.legend(fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "tissue_damage_front.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    which = sys.argv[3:] or ["shear", "ring", "large", "shell", "damage"]
    for w in which:
        {"shear": fig_shear, "ring": fig_ring, "large": fig_large, "shell": fig_shell, "damage": fig_damage}[w](root, out)
        print("done", w)
