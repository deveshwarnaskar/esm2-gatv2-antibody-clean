# Clean trained antibody GraphESM — V72 frozen ensemble

This private repository packages the latest **working V65–V74 antibody sequence-recovery architecture** into a compact, readable layout. It leaves the original research archive untouched.

**Already trained — no new training is necessary.** The four small trained adapter checkpoints are included under checkpoints/:
- v65_repl_no_graph_seed11.pt
- v65_repl_no_graph_seed23.pt
- v68_local_frame_gatv2_seed11.pt
- v68_local_frame_gatv2_seed23.pt

These are the original weights from the verified V72 run, not freshly trained replacements. They are SHA-256 checked against docs/CHECKPOINT_PROVENANCE.json.

## Start reading from here

1. **src/antibody_graph/foundation.py** — pretrained ESM-2 and ProteinMPNN-CMLM loading and frozen structural prior.
2. **src/antibody_graph/model.py** — the exact V68 CrossGraph / GraphESM model and trainable correction head.
3. **src/antibody_graph/inference.py** — load four trained adapters and combine predictions using the locked V72 formula.
4. **tests/** — simple tests for the graph and selective ensemble.
5. **docs/START_HERE.md** — beginner-level navigation.

You do not have to read the V1–V64 research scripts to understand this package.

## How the already-trained model works

Given an experimentally resolved antigen–antibody complex backbone and antigen sequence, frozen ProteinMPNN-CMLM computes initial antibody residue scores and structural representations. A trainable adapter injects structural information (optionally including learned GATv2 target-neighbor messages) after ESM-2 transformer layer 1. A trained correction head adjusts CMLM amino-acid scores.

There are **four separately trained networks**, not a single combined trainable ensemble. Frozen inference uses:

~~~text
B = (no_graph_seed11 + no_graph_seed23) / 2
G = (gatv2_seed11 + gatv2_seed23) / 2
disagree = argmax(no_graph_seed11) != argmax(no_graph_seed23)
final_logits = B + 0.25 * disagree * (G - B)
~~~

This is the V71-selected rule, frozen before V72/V73 validation; never refit it on the reused development panel.

## Local setup (no training)

The official pretrained ESM-2 8M and ProteinMPNN-CMLM foundation weights, pinned external esm/ and byprot/ Python source, and private processed development-validation structures are intentionally **NOT in GitHub**. Keep these files locally:

~~~text
assets/pretrained_public/esm/
assets/pretrained_public/byprot/
assets/pretrained_public/esm2_t6_8M_UR50D.pt
assets/pretrained_public/esm2_t6_8M_UR50D-contact-regression.pt
assets/pretrained_public/proteinmpnn_cmlm.ckpt
data/validation_fouratom.pt
~~~

From the project root with a compatible PyTorch environment:

~~~bash
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m unittest discover -s tests -v

# Use saved weights on one previously visited validation complex
python -m antibody_graph.inference --cpu --limit 1

# Same saved weights on all 128 previously visited validation complexes
python -m antibody_graph.inference --cpu
~~~

Windows PowerShell: use $env:PYTHONPATH="src" instead of export. Results go into the Git-ignored reports/ folder.

## Model status and limitations

The original V72 repeated development validation had **59.862% mean per-complex interface native-AA recovery** for the selective graph ensemble versus **59.447%** for the matched two-seed no-graph model. This is a small observed effect, and the uncertainty interval included zero. The original publisher final TEST remains sealed and has not been used here.

This is **native antibody sequence reconstruction using known solved complex backbones**, not demonstrated binding affinity, specificity, de novo binder success, physical function, or model novelty. No new evaluation is allowed to use the original final publisher TEST without an independent frozen protocol.

Only load pretrained and model checkpoint files from verified, trusted sources: PyTorch checkpoint serialization can execute code with untrusted pickle objects.

## Provenance

Source: https://github.com/deveshwarnaskar/esm2-gatv2-interface-research/tree/research/v74-validation-only-component-ablation-20261028

Legacy model definition: V68, identical SHA-256 to the V72 locally staged model definition. Original research branches, negative results, PR #5/#6 and holdout remain unchanged. Files from V74 that only summarize experimental history were not copied into this clean application.


## Clean-package reproduction verified

On 2026-10-31 the clean model reproduced the original frozen V72 aggregate
metrics **exactly** on all 128 previously visited development complexes,
using original trained checkpoints and no optimizer or retraining. Five
independent unit tests also passed. See docs/VERIFIED_REPRODUCTION.md.
