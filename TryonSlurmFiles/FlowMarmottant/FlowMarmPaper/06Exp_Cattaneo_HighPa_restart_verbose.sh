#!/bin/bash

#SBATCH --job-name=MPExHoV
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_verbose_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_verbose_%j_stdout
#SBATCH -N 4
#SBATCH --ntasks-per-node=128
#SBATCH --partition=compute-long
#SBATCH -t 500:00:00
#SBATCH --no-requeue

module purge
module load gnu9 mpich

## DIAGNOSTIC restart of 06Exp_Cattaneo_HighPa from 27233cell (latest plotfile of the first restart) with verbose logging.
## Both the original run (STEP 27195) and the first restart (STEP 27351) stopped near t_sim ~9.09 us with no message.
## "STEP n starts" covers the whole coarse step (regrid + 31 level advances), so the extra output says where it sits:
##   amr.v=1                     -> "[Level L step s] ADVANCE with dt" / "Advanced N cells" for every level step
##                                  (watch the cell count for a regrid blow-up)
##   shell.kappa_s_verbose=1     -> SubcycleShellViscous N, dtau, nu_s per level step
##   thermal.subcycle_verbose=1  -> SubcycleConduction N per level step
##   visc_subcycle_verbose=1     -> SubcycleBulkViscous N per level step
##                                  (watch N climbing toward the caps 8192 / 10000 / 1000)
##
## Writes to a SEPARATE folder (output_06Exp_Cattaneo_HighPa_diag) -- the main output folder and _pre27082 are untouched.
## Reads 27233cell from the main output folder (read only; Alamo writes only to DIAG).
##
## If it stalls again:  scancel --signal=INT <jobid>
##   AMReX catches SIGINT and every rank writes Backtrace.<rank> into BT (below), showing where it is stuck:
##   grep -h -m3 "Hydro2\|Integrator\|VisMF\|MPI" $BT/Backtrace.* | sort | uniq -c | sort -rn | head -20

BASE=/mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper/output_06Exp_Cattaneo_HighPa
RST=${BASE}/27233cell                 # written by the first restart run (main output folder)
DIAG=${BASE}_diag
BT=${BASE}_diag_backtrace

if [ ! -f "$RST/Header" ] || [ ! -d "$RST/Level_0" ]; then
  echo "ERROR: $RST is missing or incomplete (need Header and Level_0)"; exit 1
fi
mkdir -p "$BT" || exit 1
cd "$BT" || exit 1                       # Backtrace.<rank> files land in the working directory

echo "restart from $RST -> $DIAG  (backtraces -> $BT)"

srun --mpi=pmi2 --kill-on-bad-exit=1 /home/ttryon/flames/bin/hydro2-3d-g++ /home/ttryon/flames/tests/FlowMarmottant/MarmPaper/input_06Exp_Cattaneo_HighPa \
     restart=$RST \
     plot_file=$DIAG \
     amr.v=1 \
     shell.kappa_s_verbose=1 \
     thermal.subcycle_verbose=1 \
     visc_subcycle_verbose=1
