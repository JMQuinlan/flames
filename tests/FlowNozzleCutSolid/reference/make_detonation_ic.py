#!/usr/bin/env python3
"""[2026-12-17] Quasi-1D isentropic steady flow of the reactive nozzle (input_Detonation): M(x) from A/A* = h(x)/ht,
subsonic upstream of the throat, supersonic downstream, gamma = 1.2 (the one-step detonation gas).  Fits M(x) on each
branch with a polynomial in s = x/xt (upstream) or (x-xt)/Ld (downstream) and prints the IC expressions.
    python3 tests/FlowNozzleCutSolid/reference/make_detonation_ic.py
"""
import numpy as np
from scipy.optimize import brentq

G = 1.2
HI, HT, HE, XT, LD = 30.0, 15.0, 30.0, 60.0, 100.0
DEG = 10


def h(x):
    x = np.asarray(x, float)
    up = HT + (HI - HT) * 0.5 * (1 + np.cos(np.pi * np.clip(x, 0, None) / XT))
    dn = HT + (HE - HT) * 0.5 * (1 - np.cos(np.pi * np.clip(x - XT, None, LD) / LD))
    return np.where(x <= XT, up, dn)


def area_ratio(M):
    return (1 / M) * ((2 / (G + 1)) * (1 + 0.5 * (G - 1) * M * M)) ** ((G + 1) / (2 * (G - 1)))


def mach(x, sup):
    ar = float(h(x) / HT)
    if ar <= 1 + 1e-12:
        return 1.0
    return brentq(lambda M: area_ratio(M) - ar, 1.0 + 1e-12, 20.0) if sup else brentq(lambda M: area_ratio(M) - ar, 1e-6, 1.0 - 1e-12)


def fit(xs, sup, s):
    M = np.array([mach(x, sup) for x in xs])
    c = np.polynomial.polynomial.polyfit(s, M, DEG)
    err = np.max(np.abs(np.polynomial.polynomial.polyval(s, c) - M) / M)
    return c, err, M


def horner(c, var):
    e = "%.10e" % c[-1]
    for a in c[-2::-1]:
        e = "(%.10e + %s*%s)" % (a, var, e)
    return e


xu = np.linspace(0, XT, 400); xd = np.linspace(XT, XT + LD, 400)
cu, eu, Mu = fit(xu, False, xu / XT)
cd, ed, Md = fit(xd, True, (xd - XT) / LD)
print("# fit max rel error: upstream %.2e, downstream %.2e;  M_in %.4f, M_exit %.4f" % (eu, ed, Mu[0], Md[-1]))
su = "(min(max(x,0.0),%g)/%g)" % (XT, XT)
sd = "(min(max(x-%g,0.0),%g)/%g)" % (XT, LD, LD)
M = "((x <= %g)*%s + (x > %g)*%s)" % (XT, horner(cu, su), XT, horner(cd, sd))
print("M =", M)


# ------------------------------------------------------------------ deck
T = "(1.0/(1.0 + %g*%s*%s))" % (0.5 * (G - 1), M, M)                 # T/T0 (T0 = 1)
RHO = "%s^%g" % (T, 1 / (G - 1))                                       # rho/rho0
P = "%s^%g" % (T, G / (G - 1))                                         # p/p0
U = "(%s*sqrt(%g*%s))" % (M, G, T)                                     # M c, c = sqrt(gamma R T), R = 1
KER = "(abs(x - %g) < %g)" % (XT, 5.0)
NK = "(abs(x - %g) >= %g)" % (XT, 5.0)
phi = open(__import__("os").path.join(__import__("os").path.dirname(__file__), "..", "input")).read()
expr = [l for l in phi.splitlines() if l.startswith("cutsolid.phi.ic.expression.region0")][0].split("=", 1)[1].strip()
import os
tmpl = open(os.path.join(os.path.dirname(__file__), "input_Detonation.tmpl")).read()
deck = tmpl.format(PHI=expr, RHO="%s*%s + 2.0*%s" % (RHO, NK, KER), P="%s*%s + 60.0*%s" % (P, NK, KER),
                   U="%s*%s" % (U, NK), FUEL="1.0*" + NK, PROD="1.0*" + KER, HI=HI, HT=HT, HE=HE, XT=XT, LD=LD,
                   MIN=Mu[0], MEX=Md[-1])
open(os.path.join(os.path.dirname(__file__), "..", "input_Detonation"), "w").write(deck)
print("wrote input_Detonation")
