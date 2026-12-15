source /tmp/rh.sh
rm -f $S7/jobs-g
for d in sn pp; do
  echo "arm B $d dev g-t1.5-r1 --layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill none" >> $S7/jobs-g
  echo "arm B $d dev g-t1.5-L0.3-r1 --layer-guard --tau 1.5 --margin 0.02 --min-len 0.3 --rescore 1 --fill none" >> $S7/jobs-g
  echo "arm B $d dev g-t1.5-r1-s1 --layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill background --grow-steps 1" >> $S7/jobs-g
  echo "arm B $d dev g-z1.5-r1 --layer-guard --z 1.5 --margin 0.02 --rescore 1 --fill none" >> $S7/jobs-g
  echo "arm B $d dev g-t1.5-r1-att --layer-guard --tau 1.5 --margin 0.02 --rescore 1 --fill none --keep-attached 0.05" >> $S7/jobs-g
  echo "arm B $d dev g-t1.5-L0.3-r1-s1 --layer-guard --tau 1.5 --margin 0.02 --min-len 0.3 --rescore 1 --fill background --grow-steps 1" >> $S7/jobs-g
done
run_jobs $S7/jobs-g
echo GDONE
