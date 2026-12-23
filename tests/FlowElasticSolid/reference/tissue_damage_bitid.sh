#!/bin/bash
# [2026-12-16] bit-identity decks for elastic.damage (default off).  usage: tissue_damage_bitid.sh <binary> <tag> <outdir>
B=$1; T=$2; O=$3; W=$(cd $(dirname $0)/../../.. && pwd)
cd $W; mkdir -p $O
run() { n=$(basename $1); shift; mpirun --bind-to none --oversubscribe -np 2 $B tests/$d plot_file=$O/${T}_$n "$@" > $O/${T}_$n.log 2>&1 < /dev/null; }
d=FlowElasticSolid/input_1D_ShockImpact;  run $d
d=FlowElasticSolid/input_1D_TiSpallation; run $d stop_time=0.1
d=FlowAcoustic/input_AcousticBC;          run $d
echo finished $T
