# Data Layout

Training reads dataset assets and AE-graph assets from two separate folders.
Paths are indexed by `asset_manifest.json`.

Default local layout:

```text
dataset_assets/
  <dataset>/<dataset>_feat.npy
  <dataset>/<dataset>_label.npy
  <dataset>/<dataset>_adj.npy

ae_graph_assets/
  <dataset>/ae_graph.txt
```

Use external folders by passing:

```bash
python train.py --dataset cora --dataset_dir /path/to/dataset_assets --ae_graph_dir /path/to/ae_graph_assets
```
