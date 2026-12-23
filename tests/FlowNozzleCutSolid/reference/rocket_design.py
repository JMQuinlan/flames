#!/usr/bin/env python3
"""[2026-12-20] Quasi-1-D design of the PLANAR (2-D) rocket engine of input_Rocket_Engine, in the solver's units
(ideal gas gamma 1.2, cp 6, cv 5, R = cp - cv = 1; one-step Fuel -> Product, heat of reaction Q = 50 per unit mass).

    python3 tests/FlowNozzleCutSolid/reference/rocket_design.py [--pe 1.3] [--ht 12] [--cr 3] [--cells 4] [--json f]

Engine layout (x along the axis, half-heights h; the run is a half domain, y >= 0):
  x = 0           injector plate: fresh premixed gas, T = 1, fixed mass flux (nscbc.xlo.patch + patch.T)
  0 .. Lc         constant-area combustion chamber, half-height hc = CR*ht; the mixture burns in a flame holder
                  (pilot box at x = 10-60, burn time 15), so the chamber is filled with burnt gas at LOW Mach (heat release at M << 1)
  Lc .. Lc+Lcv    cosine converging section hc -> ht
  throat          half-height ht
  .. + Ld         cosine diverging section ht -> he, exit wall angle 0 (parallel exit flow, no divergence loss)
Design targets: burnt-gas stagnation pressure p0 (default 1 = 10 atm) and EXIT pressure pe = (--pe) x ambient
(slightly under-expanded, default 1.3), ambient p_a = 0.1 (1 atm), T_a = 1.

Theory used (all textbook quasi-1-D gas dynamics, e.g. Anderson, Modern Compressible Flow, ch. 3-5, and
Sutton & Biblarz, Rocket Propulsion Elements, ch. 3):
  * isentropic area-Mach relation and stagnation ratios;
  * Rayleigh flow (constant-area heat addition) for the chamber: fresh -> burnt at fixed mass flux and impulse;
  * ideal thrust F = mdot u_e + (p_e - p_a) A_e, thrust coefficient C_F = F/(p0 A*), for the FULL (two-sided)
    planar nozzle per unit depth (quasi-1-D thrust theory is the same for planar and axisymmetric nozzles; only the
    divergence factor differs: lambda = sin(a)/a planar wedge, (1 + cos a)/2 conical; a = exit half-angle, here 0);
  * fully expanded jet (p = p_a) Mach M_j and half-height h_j (mass conservation, isentropic);
  * shock-cell (diamond) length from LINEAR theory for a PLANAR jet: Mach waves from the lip cross the jet at the
    Mach angle, reflect off the axis (symmetry) and off the free boundary (with a sign change), so the pattern
    repeats after 4 crossings: L_s = 4 h_j sqrt(M_j^2 - 1)  (axisymmetric analogue: Prandtl-Pack 1.31 D sqrt(M^2-1)).
    This is an ESTIMATE, to be checked against the simulation;
  * mixing-layer growth for the domain height: d(delta)/dx = 0.17 Phi(Mc) with the compressibility factor
    Phi = 0.23 + 0.77 exp(-3.0 Mc^2) (a commonly used fit to the Langley experimental curve) and the convective
    Mach number Mc = (u_j - 0)/(c_j + c_a).  Also an estimate.
"""
import argparse, json, math
import numpy as np
from scipy.optimize import brentq

G, CP, CV = 1.2, 6.0, 5.0
R = CP - CV
Q = 50.0


# ------------------------------------------------------------------ gas dynamics
def T_T0(M): return 1.0 / (1.0 + 0.5 * (G - 1) * M * M)
def p_p0(M): return T_T0(M) ** (G / (G - 1))
def rho_rho0(M): return T_T0(M) ** (1 / (G - 1))


def area_ratio(M):
    return (1 / M) * ((2 / (G + 1)) * (1 + 0.5 * (G - 1) * M * M)) ** ((G + 1) / (2 * (G - 1)))


def M_from_area(ar, sup):
    if ar <= 1 + 1e-12: return 1.0
    return brentq(lambda M: area_ratio(M) - ar, 1 + 1e-12, 50) if sup else brentq(lambda M: area_ratio(M) - ar, 1e-8, 1 - 1e-12)


def M_from_p(pr):            # p/p0 -> M (isentropic)
    return math.sqrt(2 / (G - 1) * (pr ** (-(G - 1) / G) - 1))


def mdot_per_throat(p0, T0):  # choked mass flux per unit throat area
    return p0 * math.sqrt(G / (R * T0)) * (2 / (G + 1)) ** ((G + 1) / (2 * (G - 1)))


def rayleigh_T0(M):          # T0/T0* (Rayleigh line)
    return 2 * (G + 1) * M * M * (1 + 0.5 * (G - 1) * M * M) / (1 + G * M * M) ** 2


def rayleigh_p0(M):          # p0/p0*
    return (G + 1) / (1 + G * M * M) * ((2 / (G + 1)) * (1 + 0.5 * (G - 1) * M * M)) ** (G / (G - 1))


def prandtl_meyer(M):
    a = math.sqrt((G + 1) / (G - 1))
    return a * math.atan(math.sqrt((M * M - 1) / a ** 2)) - math.atan(math.sqrt(M * M - 1))


# ------------------------------------------------------------------ geometry
def contour(x, d):
    """wall half-height h(x) and slope h'(x) of the design dict d (numpy, vectorised)."""
    x = np.asarray(x, float)
    hc, ht, he, Lc, Lcv, Ld = d["hc"], d["ht"], d["he"], d["Lc"], d["Lcv"], d["Ld"]
    xt = Lc + Lcv
    s1 = np.clip((x - Lc) / Lcv, 0, 1); s2 = np.clip((x - xt) / Ld, 0, 1)
    h = np.where(x <= Lc, hc, np.where(x <= xt, ht + (hc - ht) * 0.5 * (1 + np.cos(np.pi * s1)),
                                       ht + (he - ht) * 0.5 * (1 - np.cos(np.pi * s2))))
    dh = np.where(x <= Lc, 0.0, np.where(x <= xt, -(hc - ht) * 0.5 * np.pi / Lcv * np.sin(np.pi * s1),
                                         (he - ht) * 0.5 * np.pi / Ld * np.sin(np.pi * s2)))
    return h, dh


def design(pe_ratio=1.3, ht=12.0, cr=3.0, p0=1.0, p_a=0.1, T_a=1.0, T_fresh0=1.0, theta_div=12.0, theta_cv=30.0,
           Lc=None, n_cells=4, dx=1.0, wall=6.0):
    d = dict(gamma=G, cp=CP, cv=CV, Q=Q, p0=p0, p_a=p_a, T_a=T_a, pe_ratio=pe_ratio, ht=ht, cr=cr, dx=dx, wall=wall)
    T0b = T_fresh0 + Q / CP                                  # adiabatic burnt stagnation temperature
    d["T0_fresh"], d["T0_burnt"] = T_fresh0, T0b
    # ---- nozzle exit
    pe = pe_ratio * p_a
    Me = M_from_p(pe / p0); are = area_ratio(Me)
    d.update(pe=pe, Me=Me, area_ratio_exit=are, he=ht * are)
    Te = T0b * T_T0(Me); ce = math.sqrt(G * R * Te); ue = Me * ce; rhoe = pe / (R * Te)
    d.update(Te=Te, ue=ue, rhoe=rhoe, ce=ce)
    # ---- chamber (burnt side): low-Mach, from the contraction ratio
    hc = cr * ht; Mb = M_from_area(cr, False)
    d.update(hc=hc, M_chamber_burnt=Mb, p_chamber=p0 * p_p0(Mb), T_chamber=T0b * T_T0(Mb))
    # ---- Rayleigh: fresh state at the injector that burns to the burnt state at constant area
    T0star = T0b / rayleigh_T0(Mb)
    Mf = brentq(lambda M: rayleigh_T0(M) - T_fresh0 / T0star, 1e-8, Mb)
    p0star = p0 / rayleigh_p0(Mb); p0f = p0star * rayleigh_p0(Mf)
    Tf = T_fresh0 * T_T0(Mf); pf = p0f * p_p0(Mf); rhof = pf / (R * Tf); uf = Mf * math.sqrt(G * R * Tf)
    d.update(M_fresh=Mf, p0_fresh=p0f, p_fresh=pf, T_fresh=Tf, rho_fresh=rhof, u_fresh=uf,
             mdot_injector=rhof * uf, rayleigh_p0_loss=1 - p0 / p0f)
    # ---- mass flow (half nozzle and full)
    mt = mdot_per_throat(p0, T0b) * ht                        # half nozzle, per unit depth
    d.update(mdot_half=mt, mdot_full=2 * mt, mdot_check_injector_half=rhof * uf * hc)
    # ---- ideal thrust, full nozzle per unit depth
    F = 2 * mt * ue + (pe - p_a) * 2 * d["he"]
    F_opt = 2 * mt * T0b ** 0.5 * math.sqrt(2 * G * R / (G - 1) * (1 - (p_a / p0) ** ((G - 1) / G)))  # p_e = p_a
    d.update(thrust_ideal=F, CF=F / (p0 * 2 * ht), thrust_optimum_expansion=F_opt, CF_opt=F_opt / (p0 * 2 * ht),
             Isp_like=F / (2 * mt), c_star=p0 * 2 * ht / (2 * mt))
    # ---- lengths: wall angles
    Ld = 0.5 * math.pi * (d["he"] - ht) / math.tan(math.radians(theta_div))
    Lcv = 0.5 * math.pi * (hc - ht) / math.tan(math.radians(theta_cv))
    Lc = Lc if Lc is not None else max(2.0 * hc, 40.0)
    d.update(Lc=Lc, Lcv=Lcv, Ld=Ld, x_throat=Lc + Lcv, x_exit=Lc + Lcv + Ld, theta_div_max=theta_div, theta_cv_max=theta_cv)
    # ---- jet
    Mj = M_from_p(p_a / p0); hj = ht * area_ratio(Mj); bj = math.sqrt(Mj * Mj - 1)
    Ls = 4 * hj * bj
    Tj = T0b * T_T0(Mj); cj = math.sqrt(G * R * Tj); uj = Mj * cj; ca = math.sqrt(G * R * T_a)
    Mc = uj / (cj + ca); phi_c = 0.23 + 0.77 * math.exp(-3.0 * Mc * Mc); grow = 0.17 * phi_c
    d.update(Mj=Mj, hj=hj, shock_cell_length=Ls, lip_turn_deg=math.degrees(prandtl_meyer(Mj) - prandtl_meyer(Me)),
             uj=uj, Mc=Mc, mixing_growth=grow)
    # ---- domain
    plume = n_cells * Ls
    xmax = d["x_exit"] + plume + 80.0                          # n shock cells + outflow margin
    delta = grow * plume                                       # mixing-layer thickness at the end of the box
    ymax = max(hj + delta, hc + wall) * 3.0 + 20.0             # 3x the plume (or engine) half-width + sponge
    blk = 8 * dx
    xmax = math.ceil(xmax / blk) * blk; ymax = math.ceil(ymax / blk) * blk
    d.update(n_cells=n_cells, xmax=xmax, ymax=ymax, plume_halfwidth_end=hj + delta)
    # ---- cost (cells, time step, transit time)
    smax = max(ue + ce, uj + cj, math.sqrt(G * R * T0b))
    dt = 0.3 * dx / smax
    d.update(ncell=int(xmax / dx) * int(ymax / dx), dt_est=dt, transit_time=plume / uj)
    return d


def report(d):
    f = lambda k, fmt="%.4g": fmt % d[k]
    print("PLANAR ROCKET DESIGN (solver units: p_a = %g is 1 atm, T_a = %g)" % (d["p_a"], d["T_a"]))
    print("  burnt stagnation p0 %s, T0 %s (fresh T0 %s + Q/cp)" % (f("p0"), f("T0_burnt"), f("T0_fresh")))
    print("  exit:    pe/pa %s  Me %s  Ae/A* %s  he %s  ue %s  Te %s" % (f("pe_ratio"), f("Me"), f("area_ratio_exit"), f("he"), f("ue"), f("Te")))
    print("  chamber: hc %s (CR %s)  burnt M %s  p %s  T %s" % (f("hc"), f("cr"), f("M_chamber_burnt"), f("p_chamber"), f("T_chamber")))
    print("  fresh at injector: M %s  u %s  rho %s  p %s  T %s  -> injector mass flux rho u %s" % (
        f("M_fresh"), f("u_fresh"), f("rho_fresh"), f("p_fresh"), f("T_fresh"), f("mdot_injector")))
    print("           Rayleigh stagnation-pressure loss %.2f%%  (fresh p0 %s)" % (100 * d["rayleigh_p0_loss"], f("p0_fresh")))
    print("  mass flow half %s (injector check %s), full %s" % (f("mdot_half"), f("mdot_check_injector_half"), f("mdot_full")))
    print("  lengths: chamber %s  converging %s (max %g deg)  diverging %s (max %g deg)  throat x %s  exit x %s" % (
        f("Lc"), f("Lcv"), d["theta_cv_max"], f("Ld"), d["theta_div_max"], f("x_throat"), f("x_exit")))
    print("  IDEAL THRUST (full nozzle, per unit depth) F %s  C_F %s  F/mdot %s  c* %s;  optimum expansion F %s (C_F %s)" % (
        f("thrust_ideal"), f("CF"), f("Isp_like"), f("c_star"), f("thrust_optimum_expansion"), f("CF_opt")))
    print("  jet: Mj %s  hj %s  lip turning %s deg  shock-cell length %s (linear theory)  Mc %s  growth %s" % (
        f("Mj"), f("hj"), f("lip_turn_deg"), f("shock_cell_length"), f("Mc"), f("mixing_growth")))
    print("  DOMAIN for %d cells: x <= %s, y <= %s (plume half-width at the end ~%s), %s cells, dt ~%s, transit %s" % (
        d["n_cells"], f("xmax"), f("ymax"), f("plume_halfwidth_end"), f("ncell", "%d"), f("dt_est"), f("transit_time")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pe", type=float, default=1.3, help="exit / ambient pressure")
    ap.add_argument("--ht", type=float, default=12.0, help="throat half-height (cells at dx = 1)")
    ap.add_argument("--cr", type=float, default=3.0, help="chamber contraction ratio hc/ht")
    ap.add_argument("--cells", type=int, default=4, help="shock cells to fit in the box")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    d = design(pe_ratio=a.pe, ht=a.ht, cr=a.cr, n_cells=a.cells)
    report(d)
    if a.json:
        json.dump(d, open(a.json, "w"), indent=1)
