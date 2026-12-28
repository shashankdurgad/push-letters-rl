#!/bin/bash
# run a script inside the Isaac Lab environment
export OMNI_KIT_ACCEPT_EULA=YES LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd ~/robotics/letters; s=$(realpath $1); shift; cd ~/robotics/IsaacLab; exec .venv/bin/python $s "$@"
