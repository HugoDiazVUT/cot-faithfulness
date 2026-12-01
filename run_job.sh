#!/bin/bash
#PBS -N cot_run
#PBS -l select=1:ncpus=4:mem=24gb:ngpus=1:gpu_cap=compute_75:gpu_mem=10gb:scratch_local=20gb
#PBS -l walltime=2:00:00
#PBS -m ae

BASE=/storage/brno2/home/xdiazrh00      # tu storage, igual en todos los nodos

module add mambaforge
mamba activate $BASE/envs/cot
mkdir -p $SCRATCHDIR/tmp
export TMPDIR=$SCRATCHDIR/tmp

# MetaCentrum pone estas variables en el scratch del job; las sobrescribimos
export HF_HOME=$BASE/.cache/huggingface
export HF_HUB_CACHE=$HF_HOME/hub
export HF_DATASETS_CACHE=$HF_HOME/datasets

cd $BASE/cot-faithfulness || { echo "no encuentro el repo" >&2; exit 1; }

python generate_cot.py --model $MODEL --dataset $DATASET --n 300 --batch_size 16 \
  || { echo "generate_cot fallo" >&2; exit 1; }
python run_interventions.py --model $MODEL --dataset $DATASET \
  --interventions truncation filler swap mistake reorder
