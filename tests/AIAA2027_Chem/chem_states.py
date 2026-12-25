#!/usr/bin/env python3
"""
Post-shock states, transport and ignition times for the reacting AIAA 2027 decks (make_chem_decks.py reads the
output, chem_states.json).  Needs Cantera:

    ../../bin/tests/venv_cantera/bin/python chem_states.py

Why this exists: the reacting decks use species.eos = pele (thermally perfect species of the dodecane_lu mechanism,
NASA-7 polynomials), so the gas is no longer the gamma = 1.4 calorically perfect air of the ../AIAA2027 decks.  The
gamma = 1.4 Rankine-Hugoniot state is not on the Hugoniot of that gas (Ms 5: it reads ~1664 K with the mechanism
thermo instead of 1670.7 K and does not satisfy the jump conditions; Nov 2026, bin/opt_validation/phys1119).  So the
post-shock state is recomputed as the FROZEN (no reaction) Rankine-Hugoniot state of the mechanism's air at the SAME
lab-frame shock speed u_s = Ms * a1, with a1 = sqrt(1.4 p1 / rho1) = 340.29 m/s the sound speed of the ../AIAA2027
air (so "the same speed" is literally the same u_s; Ms is a label).  Pre-shock p1 = 101325 Pa and T1 = 288.06 K are
those of the ../AIAA2027 decks (rho1 changes slightly: mechanism air O2/N2 = 0.233/0.767 by mass, no Ar).

Also computed (for the README expectations and the deck comments, NOT fitted to anything):
  * stagnation temperature T0 (h0 = h2 + u2^2/2, frozen composition; same h0 behind a bow shock);
  * constant-volume ignition delay of stoichiometric n-dodecane/air at (T2, p2) and at (T0, p2) (time of max dT/dt,
    search to 1 ms);
  * HP-equilibrium (adiabatic flame) temperature of stoichiometric fuel/air from the stagnation state (upper bound
    for the gas temperature next to the droplet, used as vaporization.T_gas_max);
  * mixture-averaged mu, k of the post-shock air and the diffusivity of NC12H26 in it (only used by the optional
    --transport full decks).
Optional _premix family (offered, not the default): the same u_s into pre-vaporised stoichiometric n-dodecane/air at
400 K, 1 atm (dew point 361 K; the Nov 2026 det1119 carrier).
"""
import json, math, os, sys, warnings
import numpy as np
import cantera as ct
from scipy.optimize import brentq

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
# [2026-12-24] --fuel CH4: liquid-methane column with the PelePhysics JL4 mechanism (Jones & Lindstedt 1988 global
# 4-step, 7 species) -> chem_states_CH4.json; no premix family.  Default (no option): n-dodecane / dodecane_lu, unchanged.
FUEL = sys.argv[sys.argv.index("--fuel") + 1] if "--fuel" in sys.argv else "C12"
MECHNAME, FUEL_SP, JSON_OUT = {"C12": ("dodecane_lu", "NC12H26", "chem_states.json"),
                               "CH4": ("JL4", "CH4", "chem_states_CH4.json")}[FUEL]
MECH = os.path.abspath(os.path.join(HERE, "..", "..", "ext", "AMReX-Combustion", "PelePhysics", "Mechanisms",
                                    MECHNAME, "mechanism.yaml"))
g = ct.Solution(MECH)

# ../AIAA2027/FuelDroplet/make_fuel_decks.py air
GAM, P1, R1_STUDY, CV_AIR = 1.4, 101325.0, 1.225, 717.86
R_AIR = GAM * CV_AIR - CV_AIR
T1_AIR = P1 / (R1_STUDY * R_AIR)
A1 = math.sqrt(GAM * P1 / R1_STUDY)
MACHS = (1.47, 2.0, 3.0, 5.0, 7.0, 10.0)
Y_AIR = {"O2": 0.233, "N2": 0.767}
T1_PREMIX, PHI_PREMIX = 400.0, 1.0


def Yvec(d):
    g.TPY = 300.0, P1, d
    return g.Y.copy()


def frozen_rh(T1, Y1, us):
    g.TPY = T1, P1, Y1
    r1, h1 = g.density, g.enthalpy_mass
    a1 = g.sound_speed

    def res(r2):
        p2 = P1 + r1 * us ** 2 * (1 - r1 / r2)
        h2 = h1 + 0.5 * us ** 2 * (1 - (r1 / r2) ** 2)
        g.HPY = h2, p2, Y1
        return g.density - r2

    r2 = brentq(res, 1.0001 * r1, 20 * r1, xtol=1e-13)
    p2 = P1 + r1 * us ** 2 * (1 - r1 / r2)
    h2 = h1 + 0.5 * us ** 2 * (1 - (r1 / r2) ** 2)
    g.HPY = h2, p2, Y1
    T2, a2 = g.T, g.sound_speed
    u2 = us * (1 - r1 / r2)
    try:            # Ms 10: h0 is beyond the NASA-7 fits (O2 3500 K, N2 5000 K); Cantera finds cp < 0 near 7700 K
        g.HPY = h2 + 0.5 * u2 ** 2, p2, Y1
        T0 = g.T
    except ct.CanteraError:
        T0 = float("nan")
    return dict(rho1=r1, a1=a1, T1=T1, rho2=r2, p2=p2, T2=T2, u2=u2, a2=a2, M2=u2 / a2, T0=T0)


def tau_cv(T, p, Y, tmax=1e-3):
    """Constant-volume ignition delay (max dT/dt); nan if T has not risen 400 K by tmax."""
    g.TPY = T, p, Y
    r = ct.IdealGasReactor(g, clone=True)
    n = ct.ReactorNet([r]); n.rtol = 1e-9; n.atol = 1e-15
    t, TT = [0.0], [T]
    while n.time < tmax and TT[-1] < T + 400:
        n.step(); t.append(n.time); TT.append(r.T)
    if TT[-1] < T + 400:
        return float("nan")
    t, TT = np.array(t), np.array(TT)
    return float(t[np.argmax(np.gradient(TT, t))])


def stoich_Y():
    g.TP = 300.0, P1
    g.set_equivalence_ratio(1.0, f"{FUEL_SP}:1", "O2:1,N2:3.76")
    return g.Y.copy()


def T_ad(T, p, Y):
    g.TPY = T, p, Y
    g.equilibrate("HP")
    return g.T


def transport(T, p, Y):
    """mu, k of the gas and the mixture-averaged diffusivity of a trace of NC12H26 in it."""
    Yt = Y.copy(); Yt[g.species_index(FUEL_SP)] += 1e-8; Yt /= Yt.sum()
    g.TPY = T, p, Yt
    return g.viscosity, g.thermal_conductivity, float(g.mix_diff_coeffs_mass[g.species_index(FUEL_SP)])


def main():
    Yair = Yvec(Y_AIR)
    Yst = stoich_Y()
    out = dict(mech=MECH, a1_study=A1, T1_air=T1_AIR, p1=P1, Y_air=Y_AIR, species=g.species_names,
               Y_premix={n: float(Yst[g.species_index(n)]) for n in (FUEL_SP, "O2", "N2")}, fuel=FUEL, fuel_species=FUEL_SP,
               T1_premix=T1_PREMIX, air={}, premix={})
    # dew point of the premix carrier (Antoine fit of ../AIAA2027/FuelDroplet/fluids.py)
    if FUEL == "C12":
        g.TPY = T1_PREMIX, P1, Yst
        Xf = g["NC12H26"].X[0]
        A, B, C = 4.24814, 1729.45, -82.0
        out["premix_dew_K"] = brentq(lambda T: 1e5 * 10 ** (A - B / (T + C)) - Xf * P1, 250, 480)
    fams = (("air", T1_AIR, Yair), ("premix", T1_PREMIX, Yst)) if FUEL == "C12" else (("air", T1_AIR, Yair),)
    for Ms in MACHS:
        us = Ms * A1
        for fam, T1, Y1 in fams:
            s = frozen_rh(T1, Y1, us)
            s["us"] = us
            s["Ms_local"] = us / s["a1"]
            s["mu2"], s["k2"], s["D_fuel2"] = transport(s["T2"], s["p2"], Y1)
            s["tau_T2_phi1"] = tau_cv(s["T2"], s["p2"], Yst)
            ok0 = not math.isnan(s["T0"])
            s["tau_T0_phi1"] = tau_cv(s["T0"], s["p2"], Yst) if ok0 else float("nan")
            s["T_ad_phi1_from_T0"] = T_ad(s["T0"], s["p2"], Yst) if ok0 else float("nan")
            out[fam][f"{Ms:g}"] = s
            print(f"{fam:6s} Ms {Ms:5.2f} us {us:7.1f}  rho1 {s['rho1']:.5f}  rho2 {s['rho2']:.5f}  p2 {s['p2']:.6e}  "
                  f"T2 {s['T2']:7.1f}  u2 {s['u2']:8.2f}  M2 {s['M2']:.3f}  T0 {s['T0']:7.1f}  "
                  f"tau(T2) {s['tau_T2_phi1'] * 1e6:9.3f} us  tau(T0) {s['tau_T0_phi1'] * 1e6:9.3f} us  "
                  f"Tad {s['T_ad_phi1_from_T0']:6.0f}  mu {s['mu2']:.3e}  k {s['k2']:.4f}  D {s['D_fuel2']:.3e}")
    with open(os.path.join(HERE, JSON_OUT), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
