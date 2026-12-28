#!/bin/bash
# desk.sh CKPT [desk_sim args]
cd ~/robotics/letters; export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
exec ../IsaacLab/.venv/bin/python desk_sim.py "$@"
