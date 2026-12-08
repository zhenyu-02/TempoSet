# Checkpoints

Each self-contained `TempoSet` checkpoint (`best.pt`) is approximately **1.6 MB** and is written to the seed output directory during training (`scripts/train.py`).

## Stored fields

- `state_dict`: model parameters and buffers (`strict=True` compatible with `temposet.TempoSet`).
- `model_config`: architecture settings (`d_model`, `num_layers`, `use_pair`, etc.).
- `stats`: training-only channel normalization statistics (`median`, `iqr`, `mean`, `std`, `pi`, `r0`).
- `train_config` & `selection`: training hyperparameters and validation selection metadata.

## Local evaluation

```bash
python scripts/evaluate.py \
  --checkpoint runs/p12_split1/seed44/temposet_v4/best.pt \
  --data data/P12data.zip --split-id 1 --device cpu \
  --output runs/eval_s1
```

Pretrained `.pt` weights for P12, P19, and PAM will be attached via GitHub Releases with matching SHA-256 checksums once exported.
