#!/usr/bin/env bash
set -e

# Always run from the script's directory (src/)
cd "$(dirname "$0")"

DATA_DIR="../data"
RES_DIR="../results"

# Option A: fast runs
EPOCHS=2

run() {
  ARCH=$1
  ACT=$2
  OPT=$3
  SEQ=$4
  CLIP=$5    # "yes" or "no"
  LR=$6
  LAYERS=$7
  DROP=$8

  echo "=== ARCH=$ARCH ACT=$ACT OPT=$OPT SEQ=$SEQ CLIP=$CLIP LR=$LR LAYERS=$LAYERS DROP=$DROP ==="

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
# BLOCK A: LSTM variations  #
#############################

# LSTM, ReLU, Adam, different seq_len & clipping / lr
run lstm relu adam 25  yes 0.001 2 0.5
run lstm relu adam 50  yes 0.001 2 0.5
run lstm relu adam 100 yes 0.001 2 0.5

run lstm relu adam 25  no  0.001 2 0.5
run lstm relu adam 50  no  0.001 2 0.5
run lstm relu adam 100 no  0.001 2 0.5

run lstm relu adam 25  yes 0.0005 2 0.5
run lstm relu adam 50  yes 0.0005 2 0.5
run lstm relu adam 100 yes 0.0005 2 0.5

run lstm relu adam 25  yes 0.005 2 0.5
run lstm relu adam 50  yes 0.005 2 0.5
run lstm relu adam 100 yes 0.005 2 0.5

#############################
# BLOCK B: BiLSTM grid      #
#############################

# BiLSTM with different activations, optimizers, seq_len
for ACT in relu tanh sigmoid; do
  for OPT in adam sgd rmsprop; do
    for SEQ in 50 100; do
      run bilstm "$ACT" "$OPT" "$SEQ" yes 0.001 2 0.5
    done
  done
done

#############################
# BLOCK C: Depth & Dropout  #
#############################

# LSTM depth / dropout variations
run lstm relu adam 100 yes 0.001 1 0.3
run lstm relu adam 100 yes 0.001 3 0.3
run lstm relu adam 100 yes 0.001 3 0.7
run lstm relu adam 100 yes 0.001 4 0.7

# BiLSTM depth / dropout variations
run bilstm relu adam 100 yes 0.001 1 0.3
run bilstm relu adam 100 yes 0.001 3 0.3
run bilstm relu adam 100 yes 0.001 3 0.7
run bilstm relu adam 100 yes 0.001 4 0.7

#############################
# BLOCK D: SGD stability    #
#############################

# RNN/LSTM/BiLSTM with SGD, higher lr, clipping OFF
for ARCH in rnn lstm bilstm; do
  for SEQ in 25 50 100; do
    run "$ARCH" relu sgd "$SEQ" no 0.01 2 0.5
  done
done

#############################
# BLOCK E: Repeat "best"    #
#############################

# Likely strong config: BiLSTM + ReLU + Adam + L=100 + clipping
# Repeat a few times to show stability
run bilstm relu adam 100 yes 0.001 2 0.5
run bilstm relu adam 100 yes 0.001 2 0.5
run bilstm relu adam 100 yes 0.001 2 0.5
