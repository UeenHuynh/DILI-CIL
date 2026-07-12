# Reference code (this branch only)

This branch stores the original third-party codebases referenced and analyzed in
`manuscript/main.tex`, kept separate from `main` (which contains only this project's own
pipeline/scripts/data/manuscript).

- **DeepGPT-DILI-original/** — code and data behind Le et al., "DeepGPT-DILI: Integrating Graph
  Convolutional Networks and Large Language Model Embeddings for Accurate Drug-Induced Liver
  Injury Prediction" (ELAMI 2025 / MICCAI workshop, LNCS 16146). Used to verify the original
  1,527-compound dataset's reported AUC (0.9142) and for the root-cause analysis in
  Section 3.5 of the manuscript.
- **DrugPredict-Wang-reimpl/** — third-party reimplementation of Wang et al.'s DMFPGA
  architecture (https://github.com/UeenHuynh/DrugPredict), source of the 1,888-compound
  benchmark dataset. Note: this repo's own reported AUC (0.977, per its README/CHANGELOG) was
  found to evaluate the model on the same DataLoader used for training (no held-out split) —
  see Section 3.5 of the manuscript for details. Not a valid generalization estimate.
