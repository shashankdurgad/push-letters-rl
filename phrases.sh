#!/bin/bash
# phrases.sh CKPT SEEDS MAX_S : spelling rate and time over several phrases in the arm-free simulator
cd ~/robotics/letters; o=$(mktemp); tot=0; n=0
for t in "HAPPY HOLIDAYS" "SEASONS GREETINGS" "TRAINED LOCALLY" "THE QUICK BROWN FOX"; do
  ./desk.sh $1 --text "$t" --seeds $2 --jobs 16 --max_s $3 > $o 2>/dev/null
  echo "$t: $(tail -n 1 $o)  median $(grep -o '"sim_s": [0-9]*' $o | cut -d' ' -f2 | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}') s, pulls $(grep -o '"pulls": [0-9]*' $o | awk '{s+=$2} END{if(NR) printf "%.1f", s/NR}')"
done; rm -f $o
