#!/usr/bin/env python3
"""
MarmPaper 07Exp: the APS Gallery of Fluid Motion V0076 bubble (Cattaneo, Presse, Shakya, Supponen) -- uncoated air,
R0 = 36 um, under a glass substrate (top face of the domain), 30 kPa at 100 kHz (deck ../input_07Exp_Gallery_V0076).
The 06Exp analysis against the video, aligned on the first jet (gallery_07exp.py has the details).

Outputs (<figdir>/<stem>..., .png + .eps; simulation time, burst start = 0):
  _R, _R_full (+ _noKM)   R(t): video projected-area radius R_A, Num. R_A / R_vol, free-field KM / RP
  _modes_time, _modes_total, _modes_rebounds/   shape modes of the eta = 0.5 surface
  _pmap, _pmap_compact    p - p_inf against time and distance from the bubble centre
  _spectrum[_heatmap, _wire, _surface]          |R/R0| spectra (sub-/ultraharmonics; f_d = 100 kHz)
  _v0076, _v0076_overlay (+ _eta035)            video frames against the simulation, one to one
  GIFs: _bubble3d, _bubble_pcut, _bubble_ucut, _bubble3d_cutshell, _bubble3d_side (+ _eta035)
Everything is bundled into <figdir>/<stem>_results.tar.gz at the end (MARMPAPER_NO_BUNDLE=1 skips it).

    python3 analyze_07Exp_Gallery_V0076.py --output RUN_DIR --figdir FIG_DIR
    python3 analyze_07Exp_Gallery_V0076.py --output RUN_DIR --figdir FIG_DIR --gif-every 2 --nproc 4
    python3 analyze_07Exp_Gallery_V0076.py --output RUN_DIR --no-gif --v0076-jet 233   # figures only, jet time set
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gallery_07exp                     # noqa: E402

if __name__ == "__main__":
    gallery_07exp.main()
