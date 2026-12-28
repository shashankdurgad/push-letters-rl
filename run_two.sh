#!/bin/bash
# One PPO policy trained by two machines at once: each simulates its own worlds, gradients are averaged over the direct cable.
# Start on both:  RANK=0 HEAD=<address of the first machine> ./run_two.sh NAME [train.py args]     (RANK=1 on the second)
export WORLD_SIZE=2 LOCAL_RANK=0 RANK MASTER_ADDR=$HEAD MASTER_PORT=29511 NCCL_SOCKET_IFNAME=${NIC:-enp1s0f0np0} GLOO_SOCKET_IFNAME=${NIC:-enp1s0f0np0} NCCL_IB_HCA=${HCA:-rocep1s0f0,roceP2p1s0f0}
exec ~/robotics/letters/run.sh "$@"
