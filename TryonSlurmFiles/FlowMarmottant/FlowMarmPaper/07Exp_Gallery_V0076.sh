#!/bin/bash

#SBATCH --job-name=MPEx07
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_%j_stdout
#SBATCH -N 4
#SBATCH --ntasks-per-node=128
#SBATCH --partition=compute-long
#SBATCH -t 500:00:00

module purge
module load gnu9 mpich

## MarmPaper 07Exp_Gallery_V0076 (2026-12-03): APS Gallery of Fluid Motion V0076 first clip -- uncoated AIR bubble,
## R = 36 um, under a GLASS substrate, 30 kPa at 100 kHz.  The 06Exp HighPa layout scaled x12.2 (identical resolution:
## R0/dx 25.6, eps/dx 2, same n_cell/max_level), no shell, air.  40 cycles (400 us), plotfiles every 1 us.
## Cost estimate: ~0.8x 06Exp per cycle -> ~3-4x the 06Exp HighPa run.  Restart scripts as for 06Exp if needed.
## Smoke-tested locally 2026-12-03 (max_level 1, 27 steps, clean).  Analysis: cattaneo_06_v0076.py (video comparison).
cd /home/ttryon/flames

srun --mpi=pmi2 --kill-on-bad-exit=1 /home/ttryon/flames/bin/hydro2-3d-g++ /home/ttryon/flames/tests/FlowMarmottant/MarmPaper/input_07Exp_Gallery_V0076
