#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

DATA_DIR="../data"
RES_DIR="../results"
EPOCHS=5   # higher quality runs

run() {
  ARCH=$1
  ACT=$2
  OPT=$3
  SEQ=$4
  CLIP=$5
  LR=$6
  LAYERS=$7
  DROP=$8

  echo "=== [5 EPOCHS] ARCH=$ARCH ACT=$ACT OPT=$OPT SEQ=$SEQ CLIP=$CLIP LR=$LR LAYERS=$LAYERS DROP=$DROP ==="

  CMD=(python3 train.py
    --data_dir "$DATA_DIR"
    --results_dir "$RES_DIR"
    --architecture "$ARCH"
    --activation "$ACT"
    --optimizer "$OPT"
    --seq_len "$SEQ"
    --epochs "$EPOCHS"
    --embed_dim 100
    --hidden_size 64
    --num_layers "$LAYERS"
    --dropout "$DROP"
    --lr "$LR"
  )

  if [ "$CLIP" = "yes" ]; then
    CMD+=(--grad_clipping)
  fi

  "${CMD[@]}"
}

#############################
# GOOD MODELS (for plots)   #
#############################

# Likely strong configs – use in “best model” discussions & loss plots
run lstm  relu adam 100 yes 0.001 2 0.5
run lstm  tanh adam 100 yes 0.001 2 0.5
run bilstm relu adam 100 yes 0.001 2 0.5
run bilstm tanh adam 100 yes 0.001 2 0.5

# Sequence length comparison for best-ish config (for Acc/F1 vs len)
run bilstm relu adam 25  yes 0.001 2 0.5
run bilstm relu adam 50  yes 0.001 2 0.5
run bilstm relu adam 100 yes 0.001 2 0.5

#############################
# BAD / UNSTABLE MODELS     #
#############################

# RNN + SGD – for “worst model” loss curve
run rnn  relu sgd 100 no  0.01  2 0.5
run rnn  relu sgd 50  no  0.01  2 0.5

# LSTM + SGD short seq – another weak baseline
run lstm relu sgd 25  no  0.01  2 0.5
