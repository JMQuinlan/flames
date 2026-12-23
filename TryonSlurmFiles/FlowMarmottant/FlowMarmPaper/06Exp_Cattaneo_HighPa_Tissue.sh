#!/bin/bash

#SBATCH --job-name=MPTsHi
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_%j_stdout
#SBATCH -N 4
#SBATCH --ntasks-per-node=128
#SBATCH --partition=compute-long
#SBATCH -t 500:00:00

module purge
module load gnu9 mpich

## MarmPaper 06Exp_Cattaneo_HighPa_Tissue (2026-12-16): the 06Exp_Cattaneo_HighPa configuration with the rigid substrate
## replaced by the soft PEG hydrogel of Cattaneo et al. 2025 (E = 0.53 kPa -> G = 177 Pa), as a gel species of the
## liquid phase with the elastic cobasis model; 6 driven NSCBC faces (top face inside the gel).  See the deck header.
## Same resources as 06Exp_Cattaneo_HighPa.sh; expect it to cost more (+20% base cells, +11 fields, hllc_elastic).
## Needs hydro2-3d-g++ built from the 2026-12-16 merge (CutSolid + D1 + T1/T2, NSCBC with matching mixture species).
cd /home/ttryon/flames

srun --mpi=pmi2 --kill-on-bad-exit=1 /home/ttryon/flames/bin/hydro2-3d-g++ /home/ttryon/flames/tests/FlowMarmottant/MarmPaper/input_06Exp_Cattaneo_HighPa_Tissue
