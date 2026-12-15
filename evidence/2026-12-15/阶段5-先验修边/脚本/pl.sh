source /tmp/rh.sh
P="--tau 1.5 --margin 0.02 --fill background --grow-steps 1 --rescore 1"
rm -f $S7/jobs-pl
for d in sn pp; do
  for z in 1.0 1.5 2.0; do echo "arm B $d dev pl-z$z $P --plausible $z" >> $S7/jobs-pl; done
  echo "arm B $d dev pl-z1.5-shuffle0 $P --plausible 1.5 --size shuffle --seed 0" >> $S7/jobs-pl
  echo "arm B $d dev pl-z1.5-agnostic $P --plausible 1.5 --size agnostic" >> $S7/jobs-pl
done
run_jobs $S7/jobs-pl
echo PLDONE
