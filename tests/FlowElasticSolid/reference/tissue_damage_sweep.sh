#!/bin/bash
# D1-a sweep [2026-12-16]: homogeneous pre-stretch just below / above eps_f = 0.38 (uniaxial and simple shear)
# usage: tissue_damage_sweep.sh <binary> <output dir>
B=$1
O=$2
D=$(cd $(dirname $0)/.. && pwd)/input_TissueDamage_Homogeneous
mkdir -p $O
for kind in uni shear; do
  for f in 0.99 0.999 1.001 1.01; do
    if [ $kind = uni ]; then
      read l1 l2 g <<< $(python3 -c "import math;L=math.exp(0.38*$f);print(L, L**-0.5, 0.0)")
      l3=$l2
    else
      # simple shear: (2/sqrt3) ln lam = eps -> lam = exp(sqrt3/2 eps), g = lam - 1/lam
      read l1 l2 g <<< $(python3 -c "import math;la=math.exp(math.sqrt(3)/2*0.38*$f);print(1.0, 1.0, la-1/la)")
      l3=1.0
    fi
    for em in 0 1; do
      [ $em = 1 ] && [ $f != 1.01 ] && continue
      r=$O/${kind}_f${f}_E${em}; mkdir -p $r
      mpirun --bind-to none --oversubscribe -np 1 $B $D plot_file=$r/output elastic.damage.energy=$em \
        elastic.cobasis.ic.expression.constant.l1=$l1 elastic.cobasis.ic.expression.constant.l2=$l2 \
        elastic.cobasis.ic.expression.constant.l3=$l3 elastic.cobasis.ic.expression.constant.g=$g > $r/log 2>&1 < /dev/null
      echo "$kind $f $em $l1 $l2 $l3 $g" > $r/params
    done
  done
done
echo sweep done
