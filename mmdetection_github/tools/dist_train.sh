#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${PORT:-29549}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
DEVICE_TYPE=${DEVICE_TYPE:-cuda}
VISIBLE_DEVICES=${VISIBLE_DEVICES:-}
export DEVICE_TYPE

if [ "$DEVICE_TYPE" = "npu" ]; then
    export DIST_BACKEND=${DIST_BACKEND:-hccl}
    DEVICE_LIST_ENV=${DEVICE_LIST_ENV:-ASCEND_RT_VISIBLE_DEVICES}
else
    export DIST_BACKEND=${DIST_BACKEND:-nccl}
    DEVICE_LIST_ENV=${DEVICE_LIST_ENV:-CUDA_VISIBLE_DEVICES}
fi

if [ -n "$VISIBLE_DEVICES" ]; then
    export "$DEVICE_LIST_ENV=$VISIBLE_DEVICES"
fi

export TORCH_DISTRIBUTED_DEBUG=INFO
PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.run \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --launcher pytorch ${@:3}
