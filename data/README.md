# Data

`demo/beam_chopper_demo.npz` is a compact processed demonstration subset.  It contains two windows for each `condition × class × split` combination, with an input shape of `4 × 1024` per window.

The full benchmark dataset is not included.  To reproduce the reported experiments, use the following locations:

```text
data/raw/Sen-{class}-{condition}-L3-P1/Sen-{class}-{condition}-L3-P1-{capture}.CSV
data/processed/{class}/{class}{condition}L3P1R01/zd/{train|test}.pkl
```

Raw files are partitioned by capture: captures 1–4 form the training set and capture 5 forms the held-out test set.  Windows from a single capture are never split between training and test data.
