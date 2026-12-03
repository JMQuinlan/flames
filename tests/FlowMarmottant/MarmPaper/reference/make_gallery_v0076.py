#!/usr/bin/env python3
"""
make_gallery_v0076 -- experimental frames for cattaneo_06_v0076.py from the APS Gallery of Fluid Motion entry V0076,
"Jet formation of ultrasound-driven microbubbles near a substrate" (Cattaneo, Presse, Shakya, Supponen, ETH Zurich),
the 640 x 360 video (tareno-media.mp4).

The clip used is the first one (video 23.4 .. 36.5 s): uncoated air bubble on a glass substrate (top), R = 36 um,
P = 30 kPa, f = 100 kHz, 500k FPS (labels in the video).  It is harmonic, then half-harmonic, with a Longuet-Higgins jet
after the conical collapse of the bubble bulge every other cycle.
  * camera frames: the video plays 8 video frames per 5 camera frames (frame-rate conversion); a video frame is a new
    camera frame when it differs from the last kept one (mean |diff| > 1 grey level in the bubble window): 393 video
    frames -> 242 camera frames, 2 us apart (500k FPS), 5 per drive cycle (the radial oscillation repeats every 5).
  * scale: the 50 um bar is 70 px -> 1.40 px/um.
  * substrate: lower edge of the grey band, row 124.5 of the video (constant over the clip).
  * first jet: camera frame JET = 116 (the cone of the first conical collapse at its deepest, the frame before the
    first 'jet impact' marks); times are stored relative to it.
Output: gallery_v0076.npz next to this script -- img (n, 240, 240) uint8 (crop rows 60..300, cols 200..440 of the
video), j (camera frame index), t_us (time relative to the first jet, 2 us steps), cyc (= t_us * f, drive cycles),
px_per_um, wall_row (in the crop), R_um, p_kPa, f_Hz, jet (index into img), source.

    python3 make_gallery_v0076.py ~/Desktop/tareno-media.mp4
"""
import os
import subprocess
import sys

import numpy as np

W, H = 640, 360
T0, T1 = 23.4, 36.5          # video seconds of the R = 36 um clip
JET = 116                    # camera frame of the first conical-collapse jet
KEEP = (90, 150)             # camera frames stored: -26 .. +33 around the jet (-5.2 .. +6.6 cycles)
CROP = (60, 300, 200, 440)   # rows, cols
PPU = 70.0 / 50.0            # px/um from the 50 um bar
WALL_ROW = 124.5             # substrate (band lower edge) in video rows
F_HZ = 100e3
DT_US = 2.0                  # 500k FPS


def main(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(T0), "-t", str(T1 - T0), "-i", mp4, "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    F = np.frombuffer(raw, np.uint8).reshape(-1, H, W)
    keep = [0]
    for i in range(1, len(F)):
        d = np.abs(F[i, 100:260, 200:440].astype(float) - F[keep[-1], 100:260, 200:440]).mean()
        if d > 1.0:
            keep.append(i)
    U = F[keep]
    print("%d video frames -> %d camera frames" % (len(F), len(U)))
    j = np.arange(KEEP[0], min(KEEP[1], len(U)))
    r0, r1, c0, c1 = CROP
    img = U[j, r0:r1, c0:c1].copy()
    t = (j - JET) * DT_US
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gallery_v0076.npz")
    np.savez_compressed(out, img=img, j=j, t_us=t, cyc=t * 1e-6 * F_HZ, px_per_um=PPU, wall_row=WALL_ROW - r0,
                        R_um=36.0, p_kPa=30.0, f_Hz=F_HZ, jet=int(np.nonzero(j == JET)[0][0]),
                        source="APS Gallery of Fluid Motion V0076, Cattaneo, Presse, Shakya, Supponen (ETH Zurich): "
                               "Jet formation of ultrasound-driven microbubbles near a substrate; clip R = 36 um, "
                               "P = 30 kPa, 100 kHz, 500k FPS, glass substrate")
    print("wrote %s: %d frames, t = %+.0f .. %+.0f us about the first jet" % (out, len(j), t[0], t[-1]))


if __name__ == "__main__":
    main(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Desktop/tareno-media.mp4"))
