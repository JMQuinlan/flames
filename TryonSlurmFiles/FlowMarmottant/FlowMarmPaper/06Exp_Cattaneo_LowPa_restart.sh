#!/bin/bash

#SBATCH --job-name=MPExLoR
#SBATCH -o /mmfs1/home/ttryon/FLAMES_out/flame_%j_stdout
#SBATCH -e /mmfs1/home/ttryon/FLAMES_out/err_flame_%j_stdout
#SBATCH -N 2
#SBATCH --ntasks-per-node=128
#SBATCH --partition=compute-long
#SBATCH -t 500:00:00
#SBATCH --no-requeue

module purge
module load gnu9 mpich

## Restart of 06Exp_Cattaneo_LowPa.sh from plotfile 17427cell.  The original job stalled silently (no log for ~20 h,
## nominal dt) after one of its nodes was killed: the surviving ranks wait forever in MPI.  --kill-on-bad-exit=1 now
## ends the job instead.  Run diagnose_stall.sh on a stalled job first if in doubt.
##
## Output ends up in the SAME folder (output_06Exp_Cattaneo_LowPa), so the analysis sees one run:
##   1. Alamo renames an existing plot_file folder at startup, BEFORE it reads the restart file, so the old folder is
##      first moved here to output_06Exp_Cattaneo_LowPa_pre17427 and the restart reads 17427cell from there.
##   2. Alamo creates a fresh output_06Exp_Cattaneo_LowPa; as soon as it exists this script links the old plotfiles
##      (<= 17427) into it and puts the old thermo.dat (rows up to the restart time) there.  On a restart Alamo APPENDS
##      to thermo.dat (Integrator.cpp: only step 0 truncates), so the time series continues in the same file.
## Nothing is deleted: the old data stay in _pre17427 (the links point there -- keep that folder).
## --no-requeue: a node failure kills the job instead of silently rerunning this script.

OUT=/mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper/output_06Exp_Cattaneo_LowPa
NUM=17427
PRE=${OUT}_pre${NUM}

if [ -e "$PRE" ]; then
  echo "ERROR: $PRE already exists (script run before?).  Sort out $OUT / $PRE by hand first."; exit 1
fi
if [ ! -f "$OUT/${NUM}cell/Header" ] || [ ! -d "$OUT/${NUM}cell/Level_0" ]; then
  echo "ERROR: $OUT/${NUM}cell is missing or incomplete (need Header and Level_0).  Candidates:"
  ls -d ${OUT}*/${NUM}cell 2>/dev/null; exit 1
fi

# Restart time from the plotfile Header (line 2 = ncomp, then ncomp names, spacedim, time).
T0=$(awk 'NR==2{n=$1} NR==n+4{print $1; exit}' "$OUT/${NUM}cell/Header")
echo "restart from ${NUM}cell at t = $T0 s"

mv "$OUT" "$PRE" || exit 1
RST=$PRE/${NUM}cell

cd /home/ttryon/flames

srun --mpi=pmi2 --kill-on-bad-exit=1 /home/ttryon/flames/bin/hydro2-3d-g++ /home/ttryon/flames/tests/FlowMarmottant/MarmPaper/input_06Exp_Cattaneo_LowPa \
     restart=$RST &
PID=$!

# Wait for Alamo to create the fresh output folder (it does so before reading the restart file), then fill it.
for i in $(seq 1 600); do [ -d "$OUT" ] && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
if [ -d "$OUT" ]; then
  for p in "$PRE"/*cell; do
    n=$(basename "$p"); n=${n%cell}
    [ "$((10#$n))" -le "$NUM" ] && ln -s "$p" "$OUT/"
  done
  if [ -f "$PRE/thermo.dat" ]; then
    OLD=$(mktemp)
    awk -v t0="$T0" 'NR==1 || $1+0 <= t0+0' "$PRE/thermo.dat" > "$OLD"
    if [ -f "$OUT/thermo.dat" ]; then            # the run already appended rows: put the old ones in front
      cat "$OLD" "$OUT/thermo.dat" > "$OUT/thermo.dat.tmp" && mv "$OUT/thermo.dat.tmp" "$OUT/thermo.dat"
    else
      cp "$OLD" "$OUT/thermo.dat"
    fi
    rm -f "$OLD"
  fi
  echo "linked $(ls -d $OUT/*cell | wc -l) old plotfiles into $OUT"
else
  echo "WARNING: $OUT did not appear; link the old plotfiles from $PRE by hand"
fi

wait $PID
