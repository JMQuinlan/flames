#!/usr/bin/env python3
"""[2026-12-22] Quick test bench: spherical bubble (Keller-Miksis) in an unbounded soft viscoelastic medium.

Purpose: compare tissue constitutive models for OUR application (a coated microbubble cavitating next to / inside a
venular wall, soft tissue or tumour) with ONE fixed literature parameter set per tissue -- no fitting (user rule:
accuracy must be universal, not a force-fit parameter).

Elastic stress integral (incompressible medium, spherically symmetric, hoop stretch lambda = r/r0,
r^3 - r0^3 = R^3 - R0^3):  S_el(R) = 2 int_R^inf (tau_rr - tau_tt)/r dr = 2 int_1^{lam_R} f(lam) / (lam (lam^3 - 1)) dlam,
f(lam) = tau_rr - tau_tt for the deformation F = diag(lam^-2, lam, lam).  Laws:
  linear   : f = from the linearised (Yang & Church 2005) closed form S = -(4G/3)(1 - (R0/R)^3)
  neoHooke : f = G (lam^-4 - lam^2)                  -> closed form S = -(G/2)(5 - 4/lam_R - 1/lam_R^4) (Gaudron 2015)
  favrie   : OUR CODE (Hydro2_Solid.H, Favrie, Gavrilyuk & Saurel 2009): W = mu/4 tr((Gt-I)^2), S = -mu dev(Gt^2 - Gt),
             G = B^-1 = diag(lam^4, lam^-2, lam^-2)  ->  f = -mu (lam^8 - lam^4 - lam^-4 + lam^-2)
  (QLKV / Zener are added once the paper equations are verified -- see models.py)
Viscous (Kelvin-Voigt) part: S_v = -4 mu Rdot / R.
Keller-Miksis:  (1 - Rd/c) R Rdd + 1.5 (1 - Rd/(3c)) Rd^2 = (1 + Rd/c)(pB - pinf(t))/rho + R/(rho c) dpB/dt,
  pB = pg - 2 sigma/R + S_el + S_v,  pg = (p0 + 2 sigma/R0 - pv)(R0/R)^(3 kappa) + pv.
"""
import numpy as np
from scipy.integrate import quad, solve_ivp


def f_law(name, G):
    if name == "neoHooke":
        return lambda l: G * (l ** -4 - l ** 2)
    if name == "favrie":
        return lambda l: -G * (l ** 8 - l ** 4 - l ** -4 + l ** -2)
    if name == "linear":                      # linear elasticity in the small-strain field: tau_rr - tau_tt = -6 G e, e = lam - 1
        return lambda l: -6.0 * G * (l - 1.0)
    raise ValueError(name)


def S_el_table(name, G, lam_min=0.02, lam_max=1.0e6, n=6000):
    """tabulate S_el(lam_R) on a log grid (lam_R = R/R0)."""
    if name == "none" or G == 0.0:
        return lambda lamR: 0.0 * lamR
    if name == "linearYC":                    # Yang & Church 2005 closed form (no integral)
        return lambda lamR: -(4.0 * G / 3.0) * (1.0 - lamR ** -3)
    if name.startswith("QLKV"):               # Mancia et al. 2021 Eq. 2 (quadratic-law KV), name "QLKV:<alpha>"
        al = float(name.split(":")[1]); i = lambda L: 1.0 / L
        return lambda L: (G * (3 * al - 1) / 2 * (5 - 4 * i(L) - i(L) ** 4)
                          + 2 * G * al * (27.0 / 40 + i(L) ** 8 / 8 + i(L) ** 5 / 5 + i(L) ** 2 - 2 * L))
    f = f_law(name, G)
    lam = np.unique(np.concatenate([np.geomspace(lam_min, 1 - 1e-6, n // 2), np.geomspace(1 + 1e-6, lam_max, n // 2)]))
    def g(l):
        d = l * (l ** 3 - 1.0)
        return f(l) / d if abs(l - 1.0) > 1e-9 else 0.0
    S = np.zeros_like(lam)
    # cumulative integral from 1 outward/inward
    i1 = np.searchsorted(lam, 1.0)
    acc = 0.0
    for i in range(i1, len(lam)):
        a = 1.0 if i == i1 else lam[i - 1]
        acc += quad(g, a, lam[i], limit=200)[0]
        S[i] = 2.0 * acc
    acc = 0.0
    for i in range(i1 - 1, -1, -1):
        b = 1.0 if i == i1 - 1 else lam[i + 1]
        acc += quad(g, b, lam[i], limit=200)[0]
        S[i] = 2.0 * acc
    return lambda lamR: np.interp(lamR, lam, S)


def run(R0, f, pa, ncyc, medium, law, kappa=1.4, p0=101325.0, sigma=0.072, pv=2338.0, rho=1000.0, c=1500.0,
        mu_extra=0.0, shell=None, tmax_cycles=None, pulse="sine", nout=4000, pb0=None, tend=None, Rt0=None):
    """medium: dict(G [Pa], mu [Pa s]); law: elastic law name; mu_extra: numerical viscosity added (Pa s).
    shell: optional Marmottant dict(chi, sigma0 (initial tension), kappas)."""
    G, mu = medium["G"], medium["mu"] + mu_extra
    Sel = S_el_table(law, G)
    w = 2 * np.pi * f
    T = tend if tend is not None else (tmax_cycles or ncyc + 2) / f
    def pinf(t):
        if pulse == "sine":
            return p0 - pa * np.sin(w * t) * (t < ncyc / f)
        if pulse == "histotripsy":              # one negative half-cycle (Vlaisavljevich-type single-cycle drive)
            return p0 - pa * np.sin(w * t) * (t < 0.5 / f)
        if pulse == "E1":                       # Vlaisavljevich 2015 (E1) / Mancia 2019 (5): pA ((1+cos w(t-d))/2)^n, n 3.7
            d = 5.0e-6
            return p0 - pa * ((1 + np.cos(w * (t - d))) / 2) ** 3.7 * (abs(t - d) <= np.pi / w)
    def surf(R):
        if shell is None:
            return sigma
        Rb = R0 / np.sqrt(1 + shell["sigma0"] / shell["chi"])
        Rr = Rb * np.sqrt(1 + sigma / shell["chi"])
        return 0.0 if R <= Rb else (shell["chi"] * (R * R / Rb ** 2 - 1) if R <= Rr else sigma)
    s0 = surf(R0)
    pg0 = (p0 + 2 * s0 / R0 - pv) if pb0 is None else (pb0 - pv)   # pb0: release from rest at gas pressure pb0
    def rhs(t, y):
        R, Rd = y
        pg = pg0 * (R0 / R) ** (3 * kappa) + pv
        dpg = -3 * kappa * pg0 * (R0 / R) ** (3 * kappa) * Rd / R
        ks = 0.0 if shell is None else 4 * shell["kappas"] * Rd / R ** 2
        # Rt0: the medium starts at material radius Rt0 > R0 (liquid shell of the same density inside it)
        lamE = R / R0 if Rt0 is None else np.cbrt(1.0 + (R ** 3 - R0 ** 3) / Rt0 ** 3)
        pB = pg - 2 * surf(R) / R + Sel(lamE) - 4 * mu * Rd / R - ks
        dpB = dpg                                  # (surface / elastic / viscous rates neglected in the acoustic term)
        Rdd = ((1 + Rd / c) * (pB - pinf(t)) / rho + R * dpB / (rho * c) - 1.5 * (1 - Rd / (3 * c)) * Rd ** 2) / ((1 - Rd / c) * R)
        return [Rd, Rdd]
    def collapse(t, y):
        return y[0] - 0.02 * R0
    collapse.terminal = True
    sol = solve_ivp(rhs, (0, T), [R0, 0.0], method="LSODA", rtol=1e-8, atol=[1e-12 * R0, 1e-6],
                    t_eval=np.linspace(0, T, nout), events=collapse, max_step=1 / (200 * f), first_step=1e-12)
    R = sol.y[0]; Rd = sol.y[1]
    lam = R / R0
    out = dict(t=sol.t, R=R, Rd=Rd, Rmax=R.max() / R0, Rmin=R.min() / R0, status=sol.status,
               lam_max=lam.max(),
               # wall (r = R) stresses of the medium
               tau_el_wall_max=np.max(np.abs(f_law("neoHooke" if (law in ("neoHooke", "linearYC", "none") or law.startswith("QLKV")) else law, G)(lam))) if G > 0 else 0.0,
               tau_v_wall_max=np.max(np.abs(4 * mu * Rd / R)) if mu > 0 else 0.0,
               # Hencky hoop strain at the bubble wall (what a strain-threshold damage law sees)
               hencky_wall_max=np.max(np.abs(np.log(lam))),
               umax=np.max(np.abs(Rd)))
    return out


if __name__ == "__main__":
    # self-check of the integral reduction against the closed forms
    G = 1.0e4
    nh = S_el_table("neoHooke", G); lin = S_el_table("linear", G); yc = S_el_table("linearYC", G)
    for lR in (0.5, 0.9, 1.1, 2.0, 5.0):
        exact_nh = -(G / 2) * (5 - 4 / lR - lR ** -4)
        print("lam_R %.2f  neoHooke table %.6g  closed %.6g | linear(small strain) table %.6g  Yang-Church %.6g"
              % (lR, nh(lR), exact_nh, lin(lR), yc(lR)))
