BASE=/mnt/d/otus_program_data/otus_fastsim/priors/biased_v1
e=$(date +%s); s=$(cat $BASE/launch_epoch.txt)
echo "elapsed=$((e-s))s  procs=$(pgrep -fc '[t]4c_onia_bias_gen')"
for d in $BASE/raw/*/; do n=$(ls $d*.csv 2>/dev/null | wc -l); r=$(cat $d*.csv 2>/dev/null | wc -l); echo "$(basename $d) csv=$n rows=$r"; done