# Verified local reproduction of original V72 predictions

**Date:** 2026-10-31
**Model:** four pretrained adapter instances, original checkpoints (no retraining)
**Original source:** research/v74-validation-only-component-ablation-20261028
**Native sequence-recovery development set:** original 128 repeatedly used SAbDab2 VHH validation complexes
**Publisher original final TEST:** neither opened nor used

## What was executed

- Five Python unit tests: PASS, including no-graph zero messages, no-neighbor masking, 3D global-rotation consistency, and the fixed V72 ensemble rule.
- Inference on one original development complex: exactly reproduced original scores.
- Complete frozen 128-complex development inference using the cleaned model implementation: exactly reproduced original saved aggregate results.

## Numerical parity (local CPU)

| Metric | Original V72 reference | Clean package |
|---|---:|---:|
| No-graph two-seed full AA recovery (%) | 80.95567943528295 | 80.95567943528295 |
| No-graph two-seed interface AA recovery (%) | 59.447119501419365 | 59.447119501419365 |
| No-graph two-seed contact NLL | 1.4014858403243124 | 1.4014858403243124 |
| Selected graph ensemble full AA recovery (%) | 81.15936880931258 | 81.15936880931258 |
| Selected graph ensemble interface AA recovery (%) | 59.86239418853074 | 59.86239418853074 |
| Selected graph ensemble contact NLL | 1.3989097299054265 | 1.3989097299054265 |

Reference: the original local V72 frozen development-validation report.
Reproduction output: local reports/local_predictions_128.json (intentionally Git-ignored).
Saved model-adapter bytes and pretrained checkpoint hashes are recorded in
docs/CHECKPOINT_PROVENANCE.json.

## Explicit limitations

This is a **faithful software reproduction on an already visited development panel**,
not an independent validation experiment and not proof of binder binding,
new protein function, scientific novelty, or statistically significant GATv2 superiority.
The original publisher final TEST remains sealed. No optimization, retraining,
new test selection, or change to the original research archive was performed.

The original large ESM-2/ProteinMPNN-CMLM pretrained weights and dataset remain
local only and are intentionally excluded from the GitHub repository. The four
small model adapter checkpoints are included and SHA-256 verified.
