#!/usr/bin/env python3
"""
make_cattaneo2025_fig3 -- builds, from the Cattaneo et al. (2025) PDF,
  cattaneo2025_ed3.npz    the bright-field frames of their Extended Data Fig. 3 (jets from shape modes, PEG
                          substrate), used by cattaneo_06_ed3.py
  cattaneo2025_fig3g.dat  the points of their Fig. 3g (shape-mode wavenumber l against the equilibrium radius R0),
                          used by cattaneo_06_modes_R0.py

Source: M. Cattaneo et al., Nature Physics 21:590 (2025), https://doi.org/10.1038/s41567-025-02785-0, Extended Data
Fig. 3 (page 16) and Fig. 3g (page 5).  Open Access, CC BY 4.0: reuse allowed with attribution and an indication of
changes (figures say "adapted from Cattaneo et al. (2025), Extended Data Fig. 3, CC BY 4.0"; frames only cropped).

Extended Data Fig. 3 is one 300 ppi JPEG in the PDF (1719 x 2504 px, the frames only); the labels, scale bars and the
dashed substrate line are vector overlays.  They are located by rendering the page at 300 dpi and subtracting the JPEG
(placed 1:1 on the page):
  scale            the 10 um scale bars, 139-140 px  ->  PX_PER_UM = 13.95 (frames ~19.7 um, as Fig. 1)
  substrate row    the dashed line, the same row in every frame of a panel (+-1 px): one fixed camera crop per panel
  R0, centre       ring template (make_cattaneo2025_fig1cd._ring_centre) on the 0.0 us frame of each panel
Panels ('a', 'b_con', 'b_par', 'c'), each 11 frames: the 0.0 us initial frame, then ten frames 0.1 us apart
  a      l = 1, single conical collapse            7.6 .. 8.5 us   (R0 2.94 um)
  b_con  l = 2, double conical collapse            8.7 .. 9.6 us   (R0 4.44 um)
  b_par  l = 2, single parabolic (annular) collapse 10.8 .. 11.7 us (R0 3.30 um)
  c      l = 4, multiple conical collapses          9.3 .. 10.2 us  (R0 5.81 um)
Stored per panel: <p>_img (11, N, N) uint8 (no resampling), <p>_t (11,) us, <p>_sub_row (substrate row in the crop),
<p>_ctr0 (2,) px (column, row of the initial bubble centre), <p>_R0 um, <p>_l, <p>_us ('45' or '90' deg drive).
Times are the paper's axis (the same as their Fig. 1 / 2a; the analysis maps them onto the simulation with the
06Exp exp_shift / sim_shift).

Fig. 3g: the markers are vector circles; their centres are read from the page SVG (pdftocairo) and mapped with the
axis ticks (R0 = 1 .. 9 um, l = 0 .. 6).  Duplicates (fill + stroke) merged.  ~0.01 um reading error; the paper
quotes 80 nm (half a pixel) for the radius.

    python3 make_cattaneo2025_fig3.py [PATH/s41567-025-02785-0.pdf]      (needs pdfimages, pdftoppm, pdftocairo)
"""
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from make_cattaneo2025_fig1cd import _ring_centre    # noqa: E402

OUT_ED3 = os.path.join(_HERE, "cattaneo2025_ed3.npz")
OUT_3G = os.path.join(_HERE, "cattaneo2025_fig3g.dat")
PAGE_ED3, PAGE_F3 = 16, 5
N = 274                                                  # frame crop [px] inside the black tile borders
PANELS = {   # name: (first border row of the panel in the JPEG, t of the 10 frames [us], l, drive angle, title)
    "a": (0, 7.6, 1, "45", "Shape mode l = 1: single conical collapse"),
    "b_con": (669, 8.7, 2, "45", "Shape mode l = 2: double conical collapse"),
    "b_par": (1278, 10.8, 2, "45", "Shape mode l = 2: single parabolic collapse"),
    "c": (1948, 9.3, 4, "90", "Shape mode l = 4: multiple conical collapses"),
}


def _runs(mask):
    """Start indices of the inner side of the dark border lines: list of (first, last) index of each dark run."""
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def ed3(pdf, tmp):
    subprocess.run(["pdfimages", "-f", str(PAGE_ED3), "-l", str(PAGE_ED3), "-j", pdf, os.path.join(tmp, "e")], check=True)
    subprocess.run(["pdftoppm", "-f", str(PAGE_ED3), "-l", str(PAGE_ED3), "-r", "300", "-png", "-singlefile", pdf,
                    os.path.join(tmp, "p")], check=True)
    A = np.asarray(Image.open(os.path.join(tmp, "e-000.jpg")).convert("L"))
    P = np.asarray(Image.open(os.path.join(tmp, "p.png")).convert("L"), float)
    H, W = A.shape
    # place the JPEG on the 300 dpi page: the offset with the smallest |difference| (overlays are a few % of pixels)
    best = (np.inf, 0, 0)
    for oy in range(max(0, 273 - 40), min(P.shape[0] - H, 273 + 40) + 1):
        for ox in range(max(0, 421 - 40), min(P.shape[1] - W, 421 + 40) + 1):
            e = np.median(np.abs(P[oy:oy + H:8, ox:ox + W:8] - A[::8, ::8]))
            if e < best[0]:
                best = (e, oy, ox)
    e, oy, ox = best
    if e > 3.0:
        sys.exit("ED Fig. 3 image does not sit on the page render (median |diff| %.1f)" % e)
    D = P[oy:oy + H, ox:ox + W] - A
    # tile columns: dark vertical border lines
    dark_c = _runs((A < 90).mean(0) > 0.6)
    cols = [r[1] + 1 for r, nx in zip(dark_c, dark_c[1:]) if nx[0] - r[1] - 1 >= N]   # inner left edge of each tile
    if len(cols) != 6:
        sys.exit("expected 6 tile columns, found %s" % cols)
    out = dict(source="Cattaneo et al., Nature Physics 21:590 (2025), doi:10.1038/s41567-025-02785-0, "
                      "Extended Data Fig. 3; CC BY 4.0")
    bars = []
    for name, (r0, t0, l, us, title) in PANELS.items():
        dark_r = _runs((A[r0:r0 + 600, cols[1]:cols[1] + N] < 90).mean(1) > 0.6)
        rows = [r0 + r[1] + 1 for r, nx in zip(dark_r, dark_r[1:]) if nx[0] - r[1] - 1 >= N][:2]   # the two tile rows
        imgs, t, subs = [], [], []
        for k in range(11):                                  # 0 = initial frame (column 0, top row)
            if k == 0:
                y, x = rows[0], cols[0]
            else:
                y, x = rows[(k - 1) // 5], cols[1 + (k - 1) % 5]
            imgs.append(A[y:y + N, x:x + N].copy())
            t.append(0.0 if k == 0 else t0 + 0.1 * (k - 1))
            d = np.abs(D[y:y + 200, x:x + N]) > 40           # dashed substrate line: the row with most overlay pixels
            cnt = d.sum(1); cnt[:6] = 0
            subs.append(int(np.argmax(cnt)))
            # 10 um scale bar (initial frame and first time frame): longest bright overlay run near the bottom
            if k in (0, 1):
                Pt = P[oy + y + 180:oy + y + N, ox + x:ox + x + N] > 240
                bars.append(max(max((len(s) for s in "".join("1" if v else "0" for v in row).split("0")), default=0)
                                for row in Pt))
        subs = np.array(subs)
        sub = int(np.median(subs))
        if np.max(np.abs(subs - sub)) > 2:
            print("  [warn] %s: substrate rows vary %s" % (name, subs))
        cx, cy, r = _ring_centre(imgs[0].astype(float), (N // 2, N // 2), radii=np.arange(30, 100, 1.0), win=40)
        out.update({name + "_img": np.array(imgs, np.uint8), name + "_t": np.array(t), name + "_sub_row": sub,
                    name + "_ctr0": np.array([cx, cy], float), name + "_Rpx": float(r), name + "_l": l,
                    name + "_us": us, name + "_title": title})
    bars = np.array(bars)
    ppu = float(np.median(bars)) / 10.0
    if np.ptp(bars) > 2:
        print("  [warn] scale bars %s px" % bars)
    out["px_per_um"] = ppu
    for name in PANELS:
        out[name + "_R0"] = out[name + "_Rpx"] / ppu
        print("  %-5s  l = %d  R0 %.2f um  initial centre (%3d, %3d) px  substrate row %3d (centre %.2f um below it)  "
              "t %.1f .. %.1f us" % (name, out[name + "_l"], out[name + "_R0"], *out[name + "_ctr0"], out[name + "_sub_row"],
                                     (out[name + "_ctr0"][1] - out[name + "_sub_row"]) / ppu, out[name + "_t"][1],
                                     out[name + "_t"][-1]))
    print("  page offset (%d, %d), median |diff| %.2f; scale bars %s px -> %.3f px/um, frames %.2f um"
          % (ox, oy, e, sorted(set(bars.tolist())), ppu, N / ppu))
    np.savez_compressed(OUT_ED3, **out)
    print("wrote", OUT_ED3)


def fig3g(pdf, tmp):
    svg = os.path.join(tmp, "f3.svg")
    subprocess.run(["pdftocairo", "-svg", "-f", str(PAGE_F3), "-l", str(PAGE_F3), pdf, svg], check=True)
    s = open(svg).read()
    circ, lines = [], []
    for e in re.findall(r"<path([^>]*)/>", s):
        d = re.search(r' d="([^"]+)"', e).group(1)
        tr = re.search(r'transform="matrix\(([^)]*)\)"', e)
        v = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*", d)])
        if len(v) % 2:
            continue
        v = v.reshape(-1, 2)
        if tr:
            a, b, c, dd, ex, fy = [float(x) for x in tr.group(1).split(",")]
            X, Y = a * v[:, 0] + c * v[:, 1] + ex, b * v[:, 0] + dd * v[:, 1] + fy
        else:
            X, Y = v[:, 0], v[:, 1]
        if d.count("C") == 4 and len(d) < 400:
            circ.append((X.mean(), Y.mean(), np.ptp(X)))
        elif "C" not in d and len(v) == 2:
            lines.append((X[0], Y[0], X[1], Y[1]))
    L = np.array(lines)
    # the Fig. 3g axes box: the long horizontal + vertical lines in the lower-left quadrant of the page
    hor = L[(np.abs(L[:, 1] - L[:, 3]) < 0.01) & (np.abs(L[:, 2] - L[:, 0]) > 150) & (L[:, 1] > 440) & (L[:, 1] < 560) & (L[:, 0] < 120)]   # page 5, the panel g box
    y_bot = hor[:, 1].max(); y_top = hor[:, 1].min()
    x_l = hor[:, 0].min(); x_r = hor[:, 2].max()
    # x ticks (R0 = 1 .. 9 at the box edges), y ticks (l = 0 at the bottom .. 7 at the top, 14.9 pt apart)
    yt = np.sort(np.unique(np.round(L[(np.abs(L[:, 1] - L[:, 3]) < 0.01) & (np.abs(L[:, 2] - L[:, 0]) < 3)
                                      & (np.abs(L[:, 0] - x_l) < 0.05) & (L[:, 1] > y_top - 1) & (L[:, 1] < y_bot + 1), 1], 2)))
    dy = np.median(np.diff(yt))
    C = np.array([c for c in circ if x_l < c[0] < x_r and y_top < c[1] < y_bot and 3 < c[2] < 6])
    R0 = 1.0 + (C[:, 0] - x_l) / (x_r - x_l) * 8.0
    l = (y_bot - C[:, 1]) / dy
    pts = sorted({(round(r, 2), int(round(q))) for r, q in zip(R0, l)})
    # merge fill + stroke duplicates (same l, R0 within 0.02 um)
    merged = []
    for r, q in pts:
        if merged and merged[-1][1] == q and abs(merged[-1][0] - r) < 0.02:
            continue
        merged.append((r, q))
    M = np.array(merged)
    with open(OUT_3G, "w") as f:
        f.write("# Cattaneo et al., Nature Physics 21:590 (2025), Fig. 3g (CC BY 4.0): experimentally observed shape-mode\n"
                "# wavenumber l against the equilibrium bubble radius R0 (PEG substrate, 1 MHz), read from the PDF vector\n"
                "# markers by make_cattaneo2025_fig3.py.  Resonant radius (their red line) %.3f um.\n# R0_um  l\n"
                % (1.0 + (np.median(L[(np.abs(L[:, 0] - L[:, 2]) < 0.01) & (L[:, 0] > x_l + 1) & (L[:, 0] < x_r - 1)
                                     & (np.abs(L[:, 1] - L[:, 3]) > 50)][:, 0]) - x_l) / (x_r - x_l) * 8.0))
        for r, q in M:
            f.write("%.3f %d\n" % (r, q))
    for q in range(1, 7):
        rr = M[M[:, 1] == q, 0]
        print("  Fig. 3g l = %d: %2d bubbles, R0 %.2f .. %.2f um" % (q, len(rr), rr.min(), rr.max()) if len(rr) else "  l = %d: none" % q)
    print("wrote", OUT_3G)


def main(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        ed3(pdf, tmp)
        fig3g(pdf, tmp)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Downloads/s41567-025-02785-0.pdf"))
