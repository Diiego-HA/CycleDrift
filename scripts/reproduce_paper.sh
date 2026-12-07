#!/usr/bin/env bash
# Reproduce the paper's main table: CycleDrift and CycleDrift-Z on AFHQ and CelebA-HQ.
# For each run: train (paper recipe, 30k steps) -> translate both test splits -> evaluate.
#
#   DATA_ROOT=data OUT_ROOT=runs bash scripts/reproduce_paper.sh
#
# DATA_ROOT holds the datasets built by scripts/prepare_data.py (<DATA_ROOT>/<task>/{trainA,trainB,testA,testB}).
# One run needs about 41 GB of GPU memory and ~26 h on an A100 (bf16); an interrupted run continues where it
# stopped when the script is started again (train.py --resume). Finished runs are skipped.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data}"
OUT_ROOT="${OUT_ROOT:-runs}"
TASKS=(afhq_cat2dog afhq_dog2wild celebahq_male2female)
METHODS=(cycledrift cycledrift-z)

cd "$(dirname "$0")/.."

for task in "${TASKS[@]}"; do
  for method in "${METHODS[@]}"; do
    data="$DATA_ROOT/$task"
    run="$OUT_ROOT/$task/$method"

    # 1. Train
    if [ ! -f "$run/AB/params_ema/ema_params.pt" ] || [ ! -f "$run/BA/params_ema/ema_params.pt" ]; then
      resume=()
      [ -f "$run/checkpoint.pt" ] && resume=(--resume)
      python train.py --data_dir "$data" --output_dir "$run" --method "$method" ${resume[@]+"${resume[@]}"}
    fi

    # 2. Translate the test splits (CycleDrift-Z: 10 translations per image, <stem>__z00.png ... __z09.png)
    python translate.py --weights "$run" --direction AB --input_dir "$data/testA" --output_dir "$run/translations/AB"
    python translate.py --weights "$run" --direction BA --input_dir "$data/testB" --output_dir "$run/translations/BA"

    # 3. Score them (FID, KID, CMMD, FD-DINOv2, SSIM, DINO-Struct, LPIPS) -> $run/translations/metrics.json
    python evaluate.py --translations "$run/translations" --data_dir "$data"
  done
done
