#!/usr/bin/env python3
"""T1-c: bubble ringdown in Kelvin-Voigt tissue, spherical RADIAL slab (input_T1c_BubbleTissue_Radial3D). [2026-12-16]

  python3 t1c_bubble_check.py <run_dir> [...] [--png out.png] [--csv out.csv]

R(t) = gas length of the axis row, sum (1 - eta) dx, corrected to the radius at (y0, z0).
Fit  R = R_m + A exp(-beta t) cos(w_d t + phi)  (t > 0.3 us);  w0^2 = w_d^2 + beta^2.
Reference 1 -- linear KV (Yang & Church 2005, JASA 118:3595, S = 0):
    w0^2 = (3 kappa p_g0 + 4 G)/(rho R0^2),  beta = 2 mu/(rho R0^2) + w0^2 R0/(2 c)
Reference 1b -- CONFINED linear KV (production runs: rigid wall at r = L = 40 R0, L << acoustic wavelength, so the
liquid is compressed quasi-statically; u = A r + B/r^2, u(L) = 0, incompressible-shell inertia):
    w0^2 = [3 kappa p_g,eq + (4 G + 3 K R0^3/L^3)/(1 - R0^3/L^3)] / (rho R0^2 (1 - R0/L)),   K = rho c^2
    beta = 2 mu / ((1 - R0^3/L^3) rho R0^2 (1 - R0/L))   (no radiation: the wall returns it)
p_g,eq from the static balance of the released bubble.  (derived here, not from a paper)
Reference 2 -- Keller-Miksis (unbounded medium, for context) in a KV medium (Yang & Church 2005 eq. 1-3), same IC, fitted the same way:
    (1 - Rd/c) R Rdd + 3/2 (1 - Rd/(3c)) Rd^2 = (1 + Rd/c)(p_B - p_inf)/rho + R/(rho c) dp_B/dt
    p_B = p_g0 (R0/R)^(3 kappa) - 4 mu Rd/R - (4 G/3)(1 - (R0/R)^3)
"""
import os, sys, glob, re
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp
import yt
yt.funcs.mylog.setLevel(40)
R0, RHO, C, KAP, PINF, PB = 10e-6, 1060.0, 1580.0, 1.4, 1.0e5, 1.05e5
T0FIT = 0.3e-6


def radius_series(d):
    T = []
    for pf in glob.glob(os.path.join(d, "plt", "*cell")):
        ds = yt.load(pf)
        cg = ds.covering_grid(0, ds.domain_left_edge, ds.domain_dimensions)
        dx = ds.domain_width.d / ds.domain_dimensions
        e = np.asarray(cg[("boxlib", "eta")])[:, 0, 0]
        L = np.sum(1.0 - np.clip(e, 0, 1)) * dx[0]
        T.append((float(ds.current_time), np.sqrt(L * L + 0.25 * dx[1] ** 2 + 0.25 * dx[2] ** 2)))
    T = np.array(T)
    return T[np.argsort(T[:, 0])]


def km(G, mu, tend, n=4000):
    def f(t, y):
        R, Rd = y
        pg = PB * (R0 / R) ** (3 * KAP)
        pB = pg - 4 * mu * Rd / R - (4 * G / 3) * (1 - (R0 / R) ** 3)
        dpB_noRdd = -3 * KAP * pg * Rd / R + 4 * mu * Rd * Rd / R ** 2 - 4 * G * R0 ** 3 * Rd / R ** 4
        lhs = (1 - Rd / C) * R + 4 * mu / (RHO * C)
        rhs = (1 + Rd / C) * (pB - PINF) / RHO + R / (RHO * C) * dpB_noRdd - 1.5 * (1 - Rd / (3 * C)) * Rd * Rd
        return [Rd, rhs / lhs]
    t = np.linspace(0, tend, n)
    s = solve_ivp(f, (0, tend), [R0, 0.0], t_eval=t, rtol=1e-10, atol=1e-16, method="LSODA")
    return s.t, s.y[0]


def dfit(t, R, f0):
    k = t > T0FIT
    m = lambda t, Rm, A, b, w, ph: Rm + A * np.exp(-b * t) * np.cos(w * t + ph)
    p0 = (R[k].mean(), (R[k].max() - R[k].min()) / 2, 1e5, 2 * np.pi * f0, 0.0)
    p, _ = curve_fit(m, t[k], R[k], p0=p0, maxfev=200000)
    return dict(Rm=p[0], A=abs(p[1]), beta=p[2], wd=abs(p[3]), w0=np.sqrt(p[3] ** 2 + p[2] ** 2))


def confined(G, mu, L):
    from scipy.optimize import brentq
    K = RHO * C * C; q = (R0 / L) ** 3
    pm0 = PINF + (PB - PINF) * 1.5 * R0 * (L * L - R0 * R0) / (L ** 3 - R0 ** 3)     # mean initial liquid pressure
    xi = brentq(lambda x: PB * (1 + x) ** (-3 * KAP) - pm0 - (3 * K * q + 4 * G) * x / (1 - q), -0.5, 0.5)
    pg = PB * (1 + xi) ** (-3 * KAP)
    w0 = np.sqrt((3 * KAP * pg + (4 * G + 3 * K * q) / (1 - q)) / (RHO * R0 ** 2 * (1 - R0 / L)))
    return w0, 2 * mu / ((1 - q) * RHO * R0 ** 2 * (1 - R0 / L)), xi


def mu_eff_fit(t, R, w0, L):
    """Damped oscillator with the confined-theory w0, x(0) = x'(0) = 0, free x_eq and beta -> mu_eff (works when
    the run is overdamped, where a frequency fit is meaningless)."""
    from scipy.optimize import least_squares
    x = R / R0 - 1.0
    def model(p):
        xe, b = p
        s = np.sqrt(complex(b * b - w0 * w0)) + 1e-6 * w0; s1, s2 = -b + s, -b - s
        return np.real(xe * (1 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1)))
    r = least_squares(lambda p: (model(p) - x) / max(abs(x).max(), 1e-30), x0=(x[-1], 1.3 * w0), bounds=([-1, 0], [1, 1e9]))
    q = (R0 / L) ** 3
    return r.x[1] * (1 - q) * RHO * R0 ** 2 * (1 - R0 / L) / 2, r.x[1], np.sqrt(np.mean(r.fun ** 2))


def params(d):
    s = open(os.path.join(d, "log")).read()
    m = re.search(r"args: G=(\S+) mu=(\S+)", s)
    if m: return float(m.group(1)), float(m.group(2))
    m = re.search(r"G(\d+)(k?)_mu(\d+)", os.path.basename(os.path.normpath(d)))       # running: from the tag
    G = float(m.group(1)) * (1e3 if m.group(2) else 1.0)
    return G, (0.0 if m.group(3) == "0" else float("0." + m.group(3)[1:]))


if __name__ == "__main__":
    dirs = [a for a in sys.argv[1:] if not a.startswith("--") and os.path.isdir(a)]
    rows = []
    for d in dirs:
        G, mu = params(d)
        T = radius_series(d)
        w0l = np.sqrt((3 * KAP * PB + 4 * G) / (RHO * R0 ** 2))
        bl = 2 * mu / (RHO * R0 ** 2) + w0l ** 2 * R0 / (2 * C)
        fn = dfit(T[:, 0], T[:, 1], w0l / (2 * np.pi))
        tk, Rk = km(G, mu, T[-1, 0])
        fk = dfit(tk, Rk, w0l / (2 * np.pi))
        ds = yt.load(glob.glob(os.path.join(d, "plt", "*cell"))[0]); Ld = float(ds.domain_right_edge[0])
        wc, bc_, xi = confined(G, mu, Ld)
        me, be, rr = mu_eff_fit(T[:, 0], T[:, 1], wc, Ld)
        print(f"   oscillator fit with the confined w0: beta = {be:.4g} 1/s -> mu_eff = {me:.4g} Pa s (fit rms {rr:.2e})")
        rows.append(dict(d=d, G=G, mu=mu, T=T, tk=tk, Rk=Rk, fn=fn, fk=fk, w0l=w0l, bl=bl, wc=wc, bc=bc_, me=me))
        print(f"   confined (L = {Ld*1e6:.0f} um): f0 {wc/2/np.pi/1e3:8.2f} kHz -> Numerical {100*(fn['w0']/wc-1):+.2f}%;  beta {bc_:.4g} 1/s;"
              f"  R_eq/R0 - 1 = {xi:.4g} (Numerical mean {fn['Rm']/R0-1:.4g})")
        print(f"{os.path.basename(d):14s} G={G:8.3g} mu={mu:5.3g} | f0: Numerical {fn['w0']/2/np.pi/1e3:8.2f} kHz, KM {fk['w0']/2/np.pi/1e3:8.2f}"
              f" ({100*(fn['w0']/fk['w0']-1):+.2f}%), linear {w0l/2/np.pi/1e3:8.2f} | beta: Numerical {fn['beta']:.4g}, KM {fk['beta']:.4g},"
              f" linear {bl:.4g} 1/s | t_end {T[-1,0]*1e6:.2f} us")
    base = [r for r in rows if r["G"] == 0 and r["mu"] == 0]
    if base:
        b = base[0]
        for r in rows:
            if r["G"] > 0:
                dn = (r["fn"]["w0"] ** 2 - b["fn"]["w0"] ** 2) * RHO * R0 ** 2 / 4
                dk = (r["wc"] ** 2 - b["wc"] ** 2) * RHO * R0 ** 2 / 4
                print(f"  elastic shift G={r['G']:.3g} mu={r['mu']:.3g}: rho R0^2 (w_G^2 - w_0^2)/4 = Numerical {dn:.4g} Pa, confined linear {dk:.4g} Pa"
                      f" ({100*(dn/r['G']-1):+.1f}% / {100*(dk/r['G']-1):+.1f}% vs G)")
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w") as fo:
            fo.write("run,G,mu,f0_num_kHz,f0_confined_kHz,f0_err_pct,beta_num,beta_confined_visc,f0_unbounded_lin_kHz,mu_eff_oscfit\n")
            for r in rows:
                fo.write(f"{os.path.basename(r['d'])},{r['G']:.4g},{r['mu']:.4g},{r['fn']['w0']/2/np.pi/1e3:.4f},{r['wc']/2/np.pi/1e3:.4f},"
                         f"{100*(r['fn']['w0']/r['wc']-1):.3f},{r['fn']['beta']:.5g},{r['bc']:.5g},{r['w0l']/2/np.pi/1e3:.4f},{r['me']:.4g}\n")
    if "--png" in sys.argv:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 14})
        fig, ax = plt.subplots(figsize=(14, 8.5))
        cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        for i, r in enumerate(rows):
            lab = f"G = {r['G']/1e3:g} kPa" + (f", $\\mu$ = {r['mu']:g} Pa s" if r["mu"] > 0 else "")
            ax.plot(r["T"][:, 0] * 1e6, r["T"][:, 1] / R0, "o", ms=3.5, color=cols[i % 10], label=f"Numerical, {lab}")
            ax.plot(r["tk"] * 1e6, r["Rk"] / R0, "-", lw=1.5, color=cols[i % 10], label=f"Keller-Miksis KV, Unbounded (Yang 2005), {lab}")
        ax.set_xlabel("t [$\\mu$s]"); ax.set_ylabel("R / R$_0$")
        ax.set_title("Bubble Ringdown in Kelvin-Voigt Tissue (R$_0$ = 10 $\\mu$m)")
        ax.legend(fontsize=13, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout(); fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=150)
