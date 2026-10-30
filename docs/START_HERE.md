# Where to start in this clean trained model

Open **src/antibody_graph/foundation.py first**. The current architecture is already trained; you are reading the original working code and saved weights, not rebuilding previous experiments.

## Lesson 1 — Foundation models

Read the imports and the function load_pretrained(). It returns:
- a frozen ESM-2 8M transformer
- its amino-acid tokenizer/alphabet
- a frozen ByProt/ProteinMPNN structural encoder
- a frozen CMLM sequence decoder

Their original trained weights are stored as external local assets, not re-learned in our project.

## Lesson 2 — Protein data and prior

Read make_cmlm_features() inside inference.py. The data includes 4 backbone atoms (N, CA, C, O) per residue from the known antigen/antibody structure. The known antigen sequence is visible to the model. The true binder sequence is used for scoring after inference only. CMLM produces 20 amino-acid log-scores per binder residue and 128-dimensional structural node embeddings.

## Lesson 3 — Our graph network

Read CrossGraph inside model.py. It maps structural information from neighboring antigen residues to each binder residue. It can use mean aggregation, GATv2-style learned attention, or a zero-message no-graph condition. V68 uses a binder-local coordinate frame, correcting a global-rotation weakness of the earlier V65 implementation.

## Lesson 4 — Combined ESM model

Read GraphESM.forward() inside model.py. The trainable structural/graph projections generate a correction to the frozen ESM-2 hidden representation after layer 1. Later ESM-2 blocks produce new representations for the correction head, which adjusts CMLM's 20-class prior scores.

## Lesson 5 — Four pretrained adapter instances

Read load_checkpoints() in inference.py. Two models were trained with no extra graph (seeds 11,23), and two with GATv2 messages (seeds 11,23). The saved checkpoint files record those trainable weights. The pretrained foundation ESM-2 and CMLM weights remain frozen and external.

## Lesson 6 — Final prediction rule

Read blend_logits(). Average the two no-graph outputs into B and the two GATv2 outputs into G. Only where the two no-graph models disagree, add 25% of G minus B. This is a fixed V71-selected rule and was not refitted here.

## Lesson 7 — Verify without training

Run the 5 offline unit tests, then run inference on 1 known development validation complex. Compare with the original stored V72 per-complex result. It should have approximately 59.0909% native interface recovery for both the two-seed no-graph and selectively gated ensemble. Passing one example does not prove the architecture generalizes.

## Research boundaries

This software reconstructs native antibody sequences given experimentally solved antigen/antibody geometry. It has **not** demonstrated physical binding affinity, de novo designed binder efficacy, or confirmed statistical advantage. The final publisher TEST is sealed. The 128-complex development VALIDATION was visited repeatedly and must not be used to tune new ensemble weights.

## Original research source

https://github.com/deveshwarnaskar/esm2-gatv2-interface-research/tree/research/v74-validation-only-component-ablation-20261028
