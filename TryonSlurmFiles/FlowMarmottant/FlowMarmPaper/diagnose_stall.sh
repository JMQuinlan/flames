#!/bin/bash
## diagnose_stall.sh -- why has a running Alamo job stopped advancing?  Run on the INCLINE LOGIN node (no ssh to compute
## nodes needed).  READ-ONLY unless --backtrace is given.
##
##   bash diagnose_stall.sh <jobid> [output_folder] [--backtrace]
##
##   e.g. bash diagnose_stall.sh 123456 /mmfs1/home/ttryon/flames/bin/tests/FlowMarmottant/MarmPaper/output_06Exp_Cattaneo_LowPa
##
## Writes everything to /mmfs1/home/ttryon/FLAMES_out/stall_<jobid>.txt and prints a verdict at the end.
##
## --backtrace  (KILLS THE JOB): sends SIGINT; AMReX makes every live rank write Backtrace.<rank> into the job's working
##              directory (/home/ttryon/flames for the MarmPaper scripts), then summarizes where the ranks were.

J=$1; OUT=$2; BT=0
for a in "$@"; do [ "$a" = "--backtrace" ] && BT=1; done
[ "$OUT" = "--backtrace" ] && OUT=""
if [ -z "$J" ]; then echo "usage: bash diagnose_stall.sh <jobid> [output_folder] [--backtrace]"; exit 1; fi

LOGDIR=/mmfs1/home/ttryon/FLAMES_out
REPORT=$LOGDIR/stall_${J}.txt
exec > >(tee "$REPORT") 2>&1
hr() { echo; echo "==================== $* ===================="; }
now=$(date +%s)
age() { [ -e "$1" ] && echo "$(( (now - $(stat -c %Y "$1")) / 60 )) min ago ($(date -d @$(stat -c %Y "$1") '+%F %T'))" || echo "missing"; }

echo "stall diagnosis for job $J   $(date '+%F %T')"

hr "1. Slurm job state"
scontrol show job -dd $J 2>&1 | grep -E "JobName|JobState|Reason|RunTime|NumNodes|NodeList|BatchHost|WorkDir|StdOut|StdErr|Requeue" | sed 's/^ */  /'
NODES=$(scontrol show job $J 2>/dev/null | awk -F= '/^ *NodeList=/{print $2; exit}')
WORKDIR=$(scontrol show job $J 2>/dev/null | grep -o "WorkDir=[^ ]*" | cut -d= -f2)
STDOUT=$(scontrol show job $J 2>/dev/null | grep -o "StdOut=[^ ]*" | cut -d= -f2)
STDERR=$(scontrol show job $J 2>/dev/null | grep -o "StdErr=[^ ]*" | cut -d= -f2)
[ -z "$STDOUT" ] && STDOUT=$LOGDIR/flame_${J}_stdout
[ -z "$STDERR" ] && STDERR=$LOGDIR/err_flame_${J}_stdout

hr "2. Job steps (sacct)"
sacct -j $J --format=JobID%15,JobName%12,State%14,ExitCode,NodeList%30,Elapsed,Start 2>&1

hr "3. Health of the job's nodes"
NODE_BAD=0
if [ -n "$NODES" ]; then
  for n in $(scontrol show hostnames "$NODES"); do
    line=$(sinfo -h -N -n $n -o "%N %T %E" 2>/dev/null | head -1)
    echo "  $line"
    st=$(echo "$line" | awk '{print $2}')
    case "$st" in *idle*|*down*|*fail*|*drain*|*not_responding*|*'*'*|*maint*|*unk*) NODE_BAD=1;; esac
    if [ "$st" != "allocated" ] && [ "$st" != "mixed" ]; then
      scontrol show node $n 2>/dev/null | grep -E "State=|Reason=" | sed 's/^ */      /'
    fi
  done
else
  echo "  (job not found in scontrol -- finished?)"
fi

hr "4. Logs"
echo "  stdout $STDOUT : last written $(age "$STDOUT")"
echo "  stderr $STDERR : last written $(age "$STDERR")"
echo "  --- last finished steps:"
grep -a "STEP .* ends" "$STDOUT" 2>/dev/null | tail -5 | sed 's/^/    /'
echo "  --- last 'starts' line: $(grep -a "STEP .* starts" "$STDOUT" 2>/dev/null | tail -1)"
echo "  --- STEPDIAG (if the build has diag.step):"
grep -a "STEPDIAG" "$STDOUT" 2>/dev/null | tail -8 | cut -c1-400 | sed 's/^/    /'
echo "  --- warnings in stdout (last 10):"
grep -a -i "warning\|clamp\|nan\|abort" "$STDOUT" 2>/dev/null | tail -10 | cut -c1-300 | sed 's/^/    /'
echo "  --- stderr: node / MPI / kill messages:"
ERRMSG=$(grep -a -i -E "node fail|killed|terminat|cancel|pmi|connection|unreachable|lost|timeout|error|signal|oom|out of memory" "$STDERR" 2>/dev/null | tail -25)
echo "$ERRMSG" | cut -c1-300 | sed 's/^/    /'
echo "  --- stderr tail:"
tail -15 "$STDERR" 2>/dev/null | cut -c1-300 | sed 's/^/    /'

hr "5. Output folder"
if [ -z "$OUT" ]; then OUT=$(grep -a -o "plot_file *= *[^ ]*" "$STDOUT" 2>/dev/null | head -1 | sed 's/.*= *//'); fi
if [ -n "$OUT" ] && [ -d "$OUT" ]; then
  echo "  $OUT"
  last=$(ls -d "$OUT"/*cell 2>/dev/null | sort | tail -3)
  for p in $last; do
    h="complete"; [ -f "$p/Header" ] || h="NO HEADER (partial write?)"
    echo "    $(basename $p)  written $(age "$p")  $h"
  done
  echo "    thermo.dat last written $(age "$OUT/thermo.dat"); last row: $(tail -1 "$OUT/thermo.dat" 2>/dev/null | cut -c1-200)"
  du -sh "$OUT" 2>/dev/null | sed 's/^/    size: /'
else
  echo "  output folder not given / not found (pass it as the 2nd argument)"
fi

hr "6. Disk quota"
(mmlsquota -u $USER 2>/dev/null || quota -s 2>/dev/null || df -h /mmfs1/home) | sed 's/^/  /'

hr "7. Is it still computing? (sstat, two samples 60 s apart)"
S1=$(sstat -n -P -j ${J}.0 --format=AveCPU,MaxRSS,MaxDiskWrite 2>&1 | head -1)
echo "  t0 : AveCPU|MaxRSS|MaxDiskWrite = $S1"
sleep 60
S2=$(sstat -n -P -j ${J}.0 --format=AveCPU,MaxRSS,MaxDiskWrite 2>&1 | head -1)
echo "  t60: AveCPU|MaxRSS|MaxDiskWrite = $S2"
CPU_MOVING=unknown
if echo "$S1$S2" | grep -qi "error\|no steps\|not running\|invalid"; then CPU_MOVING=unknown
elif [ "$(echo $S1 | cut -d'|' -f1)" = "$(echo $S2 | cut -d'|' -f1)" ]; then CPU_MOVING=no
else CPU_MOVING=yes; fi
echo "  CPU time advancing: $CPU_MOVING   (MPICH spins at 100% CPU while waiting, so 'yes' does NOT prove progress)"

hr "VERDICT"
LOGMIN=$(( (now - $(stat -c %Y "$STDOUT" 2>/dev/null || echo $now)) / 60 ))
if [ "$NODE_BAD" = 1 ] || echo "$ERRMSG" | grep -qi "node fail\|killed\|unreachable\|lost"; then
  echo "  NODE FAILURE: a node of this job is down/drained or srun reported a lost/killed task.  The surviving ranks"
  echo "  wait forever in the next MPI collective, so squeue still says RUNNING while nothing advances (stdout silent"
  echo "  for $LOGMIN min).  This is not the solver.  Cancel the job and restart from the last COMPLETE plotfile above."
  echo "  Add '#SBATCH --exclude=<bad node>' to the restart if the node is still listed as bad."
elif [ "$CPU_MOVING" = no ]; then
  echo "  BLOCKED: CPU time is not advancing and no node is reported down.  Likely I/O (filesystem / quota) or a"
  echo "  hung MPI library call.  Check sections 5/6; run again with --backtrace to see where the ranks sit."
else
  echo "  NO NODE FAILURE FOUND and the ranks are busy.  Either a very slow step (see STEPDIAG / warnings above) or"
  echo "  an MPI deadlock (spinning).  Run again with --backtrace (kills the job) to see where the ranks are."
fi
echo
echo "  report saved to $REPORT"

if [ "$BT" = 1 ]; then
  hr "8. Backtraces (SIGINT -> Backtrace.<rank> in $WORKDIR)"
  [ -z "$WORKDIR" ] && WORKDIR=/home/ttryon/flames
  ls "$WORKDIR"/Backtrace.* >/dev/null 2>&1 && { echo "  old Backtrace.* files exist in $WORKDIR -- move them first"; exit 1; }
  scancel --signal=INT $J
  echo "  SIGINT sent; waiting up to 3 min for the files..."
  for i in $(seq 1 36); do sleep 5; n=$(ls "$WORKDIR"/Backtrace.* 2>/dev/null | wc -l); [ "$n" -gt 0 ] && sleep 20 && break; done
  echo "  $(ls "$WORKDIR"/Backtrace.* 2>/dev/null | wc -l) backtrace files"
  echo "  --- most common frames (count = number of ranks):"
  for f in "$WORKDIR"/Backtrace.*; do grep -a -m4 -E "Hydro2|Integrator|VisMF|FillPatch|FillBoundary|MPI|Regrid|Write" "$f" | sed 's/0x[0-9a-f]*//g'; done 2>/dev/null \
     | sort | uniq -c | sort -rn | head -20 | sed 's/^/    /'
  echo "  --- rank 0:"; head -30 "$WORKDIR"/Backtrace.0 2>/dev/null | sed 's/^/    /'
  echo "  (rank numbers missing from Backtrace.* = ranks on a dead node)"
  scancel $J 2>/dev/null
fi
