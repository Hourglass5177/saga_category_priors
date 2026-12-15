source /tmp/rh.sh
FD_sn="$T/sn-t1/saga_root/{scene}/saga"; FD_pp="$T/spp-t1h/work/{scene}"
rm -f $S7/jobs-fl
for d in sn pp; do FD=$(eval echo \$FD_$d)
  G="--feature-dir $FD --layer-guard --margin 0.02 --rescore 1"
  echo "arm B $d dev fl-t1.0-r1 $G --tau 1.0 --fill none" >> $S7/jobs-fl
  echo "arm B $d dev fl-t1.5-r1 $G --tau 1.5 --fill none" >> $S7/jobs-fl
  echo "arm B $d dev fl-t2.0-r1 $G --tau 2.0 --fill none" >> $S7/jobs-fl
  echo "arm B $d dev fl-z1.5-r1 $G --z 1.5 --fill none" >> $S7/jobs-fl
  echo "arm B $d dev fl-t1.5-r1-s1 $G --tau 1.5 --fill background --grow-steps 1" >> $S7/jobs-fl
  echo "arm B $d dev fl-feature-r1 $G --size feature --fill none" >> $S7/jobs-fl
done
cat $S7/jobs-fl | head -2
run_jobs $S7/jobs-fl
echo FLDONE
