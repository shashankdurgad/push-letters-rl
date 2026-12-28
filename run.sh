#!/bin/bash
# usage: run.sh NAME [train.py args]   (starts a detached training run)
cd ~/robotics/letters; mkdir -p runs; n=$1; shift
export LD_PRELOAD=/lib/aarch64-linux-gnu/libgomp.so.1 PYTHONUNBUFFERED=1
exec ../IsaacLab/.venv/bin/python train.py --name $n "$@" > >(grep --line-buffered -v "limit reached" > runs/$n.log) 2>&1
