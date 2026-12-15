source /tmp/rh.sh
P="--tau 1.5 --margin 0.02 --fill background --grow-steps 1 --rescore 1"
rm -f $S7/jobs-pph
for s in dev holdout; do
  [ $s = holdout ] && echo "arm B pp holdout base" >> $S7/jobs-pph
  echo "arm B pp $s sel $P" >> $S7/jobs-pph
  for c in "shuffle0 --size shuffle --seed 0" "shuffle1 --size shuffle --seed 1" "shuffle2 --size shuffle --seed 2" "agnostic --size agnostic" "quantile --size quantile" "component --size component"; do
    set -- $c; n=$1; shift; echo "arm B pp $s $n $P $*" >> $S7/jobs-pph; done
done
run_jobs $S7/jobs-pph
G=$(geo pp holdout)
for c in base shuffle0 shuffle1 shuffle2 agnostic quantile component; do
  if [ $c = base ]; then cb=$(base B pp holdout); else cb=$S7/Bppholdout/$c; fi
  echo "$PY tools/paired_bootstrap.py --base $cb --method $S7/Bppholdout/sel $G --rounds 200 --output $S7/paired-Bpp-vs-$c.json > $S7/paired-Bpp-vs-$c.log 2>&1" >> $S7/jobs-pph-paired
done
run_jobs $S7/jobs-pph-paired
echo PPHDONE
