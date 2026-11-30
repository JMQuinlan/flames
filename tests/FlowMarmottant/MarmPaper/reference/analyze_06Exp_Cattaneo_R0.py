#!/usr/bin/env python3
"""
MarmPaper 06Exp R0 sweep (decks ../input_06Exp_Cattaneo_R0_<a>p<bc>, written by make_06Exp_R0_decks.py): the 06Exp
configuration (full 3-D coated bubble under the no-slip wall, p_a = 142.3 kPa) at R0 = 3.31 .. 8.50 um, for the shape
modes of Cattaneo et al. (2025) Fig. 3 / 3g and the jets of their Extended Data Fig. 3.

The same outputs as analyze_06Exp_Cattaneo_HighPa.py (R(t) without an experiment -- these bubbles have no measured
R(t) -- shape modes, pressure map, GIFs, bundle), plus
  _ed3<panel>_overlay, _ed3<panel>_overlay_eta035   (cattaneo_06_ed3.py) the Extended Data Fig. 3 panel with this
                  bubble's R0 (b_par 3.31, b_con 4.46, c 5.83 um) with the simulated outline in red
The Fig. 1 comparison is off (it is the 2.95 um bubble).  The radius-sweep summary against Fig. 3g is
cattaneo_06_modes_R0.py (reads every sweep run).

    python3 analyze_06Exp_Cattaneo_R0.py --r0 4.46 --output RUN_DIR --figdir FIG_DIR
    python3 analyze_06Exp_Cattaneo_R0.py --r0 5.83 --output RUN_DIR --no-gif          # figures only
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import cattaneo_06_common as cc          # noqa: E402
import cattaneo_06exp as x06           # noqa: E402


def _r0_from_argv():
    for i, v in enumerate(sys.argv):
        if v == "--r0" and i + 1 < len(sys.argv):
            r = float(sys.argv[i + 1]); del sys.argv[i:i + 2]; return r
        if v.startswith("--r0="):
            r = float(v.split("=", 1)[1]); del sys.argv[i]; return r
    if any(v in ("-h", "--help") for v in sys.argv):
        return 4.46
    sys.exit("usage: analyze_06Exp_Cattaneo_R0.py --r0 R0_UM [options]   (R0 of the sweep deck, e.g. 4.46)")


def _add_args(ap):
    g = x06.add_args(ap)
    ap.set_defaults(no_fig1=True, no_ed3=False)
    return g


if __name__ == "__main__":
    r0 = _r0_from_argv()
    name = "06Exp_Cattaneo_R0_" + ("%.2f" % r0).replace(".", "p")
    deck = os.path.normpath(os.path.join(_HERE, "..", "input_" + name))
    if not os.path.isfile(deck):
        sys.exit("no deck %s (make_06Exp_R0_decks.py %.2f writes it)" % (deck, r0))
    cc.TITLE = r"06Exp, $R_0$ = %(R0_um).2f µm, %(pa_kPa).0f kPa"
    cc.main(case_tag=None, deck=deck,
            default_output="/mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper/output_" + name,
            stem=name, zoom_default=[3.0, 6.0],
            add_args=_add_args, radii=x06.radii, post=lambda *x: x06.post(*x, case_tag=None))
