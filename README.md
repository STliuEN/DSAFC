# DSAFC Public Code

This repository contains the public training code for DSAFC and the minimal
scripts needed to run the main experiments.

## Environment

Install PyTorch for your CUDA/CPU environment first if needed, then run:

```bash
pip install -r requirements.txt
```
Dataset in public:https://pan.baidu.com/s/1aH7YFEa9viMUH8fIb81j4w?pwd=qm5u 

## Data Layout

Place dataset assets and AE-graph assets in two separate folders:

Dataset assets:

```text
dataset_assets/
  reut/reut_feat.npy
  reut/reut_label.npy
  reut/reut_adj.npy
  uat/uat_feat.npy
  uat/uat_label.npy
  uat/uat_adj.npy
  ...
  cite/cite_feat.npy
  cite/cite_label.npy
  cite/cite_adj.npy
```

Each dataset folder contains the same NPY triplet naming convention as the
main experiment project: `<dataset>_feat.npy`, `<dataset>_label.npy`, and
`<dataset>_adj.npy`. The folders remain separated by dataset so that assets can
be packaged or released independently.

AE-graph assets:

```text
ae_graph_assets/
  reut/ae_graph.txt
  uat/ae_graph.txt
  amap/ae_graph.txt
  usps/ae_graph.txt
  cora/ae_graph.txt
  cite/ae_graph.txt
```

The default paths are `dataset_assets/` and `ae_graph_assets/`. You can also
specify external folders:

```bash
python train.py --dataset cora --dataset_dir /path/to/dataset_assets --ae_graph_dir /path/to/ae_graph_assets
```

## Run

Single dataset:

```bash
python train.py --dataset cora --device cuda
```

All main datasets:

```bash
python run_main.py --device cuda
```

Quick syntax/runtime smoke setting:

```bash
python train.py --dataset uat --device cpu --runs 1 --epochs 1
```

The default setting uses 10 runs per dataset with the final dataset-specific
parameters in `config.py`.
