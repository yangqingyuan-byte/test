#!/bin/bash

echo "Training Start!"

datasets_name=('SMD' 'MSL' 'PSM' 'SMAP')
models_name=('FITS' 'ModernTCN' 'PerimidFormer' 'SARAD' 'TimesNet' 'OFA' 'AnomalyTransformer' 'FGANomaly' 'CAE_M' 'MTAD_GAT' 'OmniAnomaly' 'MSCRED' 'DAGMM')

for model in "${models_name[@]}"; do
  for dataset in "${datasets_name[@]}"; do
    echo "Running model: $model on dataset: $dataset"
    python main_for_p_value.py --dataset "$dataset" --AD_Name "$model" --IGN --device "cuda:2"
    wait
  done
done

echo "Training Finished."
