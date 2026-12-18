#!/usr/bin/env python3
"""[2026-12-17] Write input_06Exp_Cattaneo_{tag}_Tissue_2D from input_06Exp_Cattaneo_{tag}_Tissue: the PLANAR 2-D
slice (3-D x-z plane -> 2-D x-y) of the soft-substrate 06Exp deck.  The bubble becomes a CYLINDER of radius R0 (a
2-D planar run; the solver has no axisymmetric mode), the gel surface is the line y = zs.
Changes: geometry / n_cell drop the 3-D y; eta IC r = sqrt(x^2 + y^2); species IC z -> y; velocity IC 2 components;
NSCBC and BC blocks: 3-D y faces removed, z faces renamed y, momentum 2 components.  Everything else unchanged.
    python3 tests/FlowMarmottant/MarmPaper/reference/make_06Exp_Tissue_2D_deck.py [HighPa|LowPa ...]
"""
import os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.dirname(HERE)

NOTE = """#@ [2d]
#@ exe=hydro2
#@ dim=2
#@
# ===== 06Exp {tag}_Tissue_2D (2026-12-17): PLANAR 2-D slice of input_06Exp_Cattaneo_{tag}_Tissue (written by
#   reference/make_06Exp_Tissue_2D_deck.py).  3-D x-z plane -> 2-D x-y: the bubble is a CYLINDER of radius R0
#   (planar 2-D; no axisymmetric mode), the PEG gel fills y > zs.  Same drive, shell, gel, S1 as the 3-D deck.
#   Caveats: a cylinder is not a sphere (different natural frequency and collapse), so this is a qualitative jet /
#   substrate test, not a Cattaneo comparison; nscbc.spherical uses the 3-D 1/r radiation term (a cylinder would
#   take ~1/(2r)).
#
"""


def make(tag):
    s = open(os.path.join(DECKS, f"input_06Exp_Cattaneo_{tag}_Tissue")).read()
    s = "\n".join(l for l in s.splitlines() if not l.startswith("#@"))

    def sub(pat, rep, count=1):
        nonlocal s
        s, n = re.subn(pat, rep, s, count=count, flags=re.M)
        assert n >= 1, pat

    for key in ("prob_lo", "prob_hi"):
        sub(rf"^(geometry\.{key}\s*=\s*)(\S+)\s+(\S+)\s+(\S+)", lambda m: f"{m.group(1)}{m.group(2)} {m.group(4)} 0.0")
    sub(r"^(amr\.n_cell\s*=\s*)(\d+)\s+(\d+)\s+(\d+)", lambda m: f"{m.group(1)}{m.group(2)} {m.group(4)}")
    sub(r"sqrt\(x\*x \+ y\*y \+ z\*z\)", "sqrt(x*x + y*y)")
    sub(r"\(\(z-zs\)/epsilon\)", "((y-zs)/epsilon)", count=0)
    sub(r"^velocity[01]\.ic\.expression\.region2.*\n", "", count=0)
    # NSCBC / BC: drop the 3-D y faces, rename z -> y
    sub(r"^(nscbc|\w+\.bc\.type)\.y(lo|hi)\b.*\n", "", count=0)
    sub(r"^(nscbc\.)z(lo|hi)\b", r"\1y\2", count=0)
    sub(r"^(\w+\.bc\.type\.)z(lo|hi)\b", r"\1y\2", count=0)
    sub(r"^(momentum\.bc\.type\.\w+\s*=\s*)(\S+)\s+(\S+)\s+(\S+)", r"\1\2 \3", count=0)
    sub(r"^(plot_file\s*=\s*\S+)", r"\1_2D")
    s = NOTE.format(tag=tag) + s
    out = os.path.join(DECKS, f"input_06Exp_Cattaneo_{tag}_Tissue_2D")
    open(out, "w").write(s.rstrip("\n") + "\n")
    print(out)


for tag in (sys.argv[1:] or ["HighPa"]):
    make(tag)
