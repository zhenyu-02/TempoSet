# TempoSet Official Checkpoints (P12 / P19 / PAM, 5 Splits Each)

This directory contains **only** the 15 canonical `TempoSet` checkpoints (seed 42 across all 5 official splits of P12, P19, and PAM; ~1.5 MB per file, ~23 MB total), matching the manuscript (*TempoSet: Learning from Remaining Channels under Sensor Blackout*). Baseline model weights are intentionally excluded.

All checkpoints use the default cross-entropy architecture (`use_miss_head=True`, `use_miss_gate=False`, `use_ema_align=False`, `use_rank=False`, `use_miss_iso=False`) and can be reloaded on CPU or GPU via `temposet.engine.load_checkpoint(..., strict=True)`.

## Stored fields

- `state_dict`: model parameters and buffers (`strict=True` compatible with `temposet.TempoSet`).
- `model_config`: architecture settings (`d_model=96`, `num_layers=3`, `use_pair=True`, `use_miss_head=True`, `use_miss_gate=False`, `use_ema_align=False`, etc.; legacy `use_jepa` keys in saved `.pt` dicts are automatically mapped on load).
- `stats`: strictly training-only channel normalization statistics (`median`, `iqr`, `mean`, `std`, `pi`, `r0`, `horizon`, `signed_values`).
- `train_config` & `selection`: training hyperparameters and validation-only selection metadata.

## Verify Checksums

```bash
cd checkpoints
shasum -a 256 -c SHA256SUMS.txt
```

## Full SHA-256 Checksums (`SHA256SUMS.txt`)

```text
e8a4a42869eb5cd3cc7ce8459868febbca8e413cc77d09ed58156eb46108a707  p12/p12_split1_seed42.pt
aad47a2c07dc53a5ccfd1a6ae199d8102da527f40060113199380fb394f256de  p12/p12_split2_seed42.pt
038a841bbfce8678b1e84f92b679fd6ac1334bd73c2b7aaaf016f9f3c824d05d  p12/p12_split3_seed42.pt
ddd9d7827f575b59c4834b3552b2db31cf0a89cf2785bd00ea7c37cf5fcd491e  p12/p12_split4_seed42.pt
141da428c5028b322126dda1f3e8d80a1e8c85883bf75259bcb69dbe3040cd65  p12/p12_split5_seed42.pt
a4ec7d05cfc55f27a5e6f3a9ca7b8ba76e9b91fb65efe9fdc6a4a7939da0e0d2  p19/p19_split1_seed42.pt
b03c40a1ece2815c9c43866a220763c6335b027b47101cc77551ef576ce9e772  p19/p19_split2_seed42.pt
76885c5c8b363f9c1d4687ac40cdc5a6116fe976b92bce5f43abc5772c49fd50  p19/p19_split3_seed42.pt
56243f3fb6ebf98d6a806834ad84fc45f8b1b329df0af994af1c055764831518  p19/p19_split4_seed42.pt
cff203686e97878ad698eb73d49c5059aefca3c1b3d7dcef371d68f2a5d8eb66  p19/p19_split5_seed42.pt
e82562e65f61d9d15e6ecdb0c2e044e8b34a17b673fbc7844c13ae8b6dae6522  pam/pam_split1_seed42.pt
b2f11375fd1d03f54cfdc4d4bd2401aac0f31f93083ebd906d33540ed5894cb2  pam/pam_split2_seed42.pt
f37654bc634c467b5ce8f0edc7126e942db12afe3cccc8eb64d510aca1b40493  pam/pam_split3_seed42.pt
7cbf4aba5fd0686a161d732fd2e8516ff939912524acdbb97b63b9ed46ff4e4f  pam/pam_split4_seed42.pt
3aed5f8d7aa50e9a6c8f6c2e4d9985a591297214a31c5e6c8c51c4d7ed535699  pam/pam_split5_seed42.pt
```
