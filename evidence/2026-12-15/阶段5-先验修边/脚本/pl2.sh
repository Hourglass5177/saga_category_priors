source /tmp/rh.sh
P="--tau 1.5 --margin 0.02 --fill background --grow-steps 1 --rescore 1"
rm -f $S7/jobs-pl2
echo "arm B pp holdout pl-z1.0 $P --plausible 1.0" >> $S7/jobs-pl2
echo "arm B pp holdout g-t1.5-r1-s1 --layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1" >> $S7/jobs-pl2
for s in dev holdout; do echo "arm B pp $s plg-z1.0 $P --plausible 1.0 --layer-guard" >> $S7/jobs-pl2; done
echo "arm B sn dev plg-z1.0 $P --plausible 1.0 --layer-guard" >> $S7/jobs-pl2
run_jobs $S7/jobs-pl2
echo PL2DONE
