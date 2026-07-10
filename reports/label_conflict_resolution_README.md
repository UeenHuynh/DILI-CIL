# Label conflict resolution — merged DeepGPT-DILI (1527) + Wang/DMFPGA (1888) dataset

## Source datasets
- **A: DeepGPT-DILI** (MICCAI ELAMI 2025 repo) — 1,527 compounds, `data_smiles/Training_Group.csv` + `Testing_Group.csv`
- **B: Wang/DMFPGA reproduction** (DrugPredict repo, https://github.com/UeenHuynh/DrugPredict) — 1,888 compounds, `benchmark dataset.csv`

## Overlap check
Canonicalized all SMILES with RDKit (`Chem.MolToSmiles`, isomeric). Overlap between A and B: 1,306 compounds (Jaccard 0.627) — confirmed genuinely different but substantially overlapping datasets, not the same data reformatted.

## Internal label conflicts found
8 rows (7 unique compounds) had **the same canonical SMILES mapped to two different binary labels**, found via `groupby(canon)['label'].nunique() > 1`. Critically, these conflicts were **internal to each source dataset** (the same molecule appears twice within one file with contradictory labels), not cross-dataset disagreement.

Since PaDEL fingerprints are a deterministic function of the canonical structure, keeping both labels for one structure means the same feature vector maps to two different targets — textbook label noise. Resolution: look up each compound's official FDA DILIRank 2.0 classification (`data/dilirank2.xlsx`) as ground truth.

## Resolution (see `label_conflict_resolution_evidence.csv`)

| Compound | FDA DILIRank vDILI-Concern | Resolution |
|---|---|---|
| Metronidazole | vLess-DILI-concern | **Resolved → label 1**, added back |
| Isosorbide Dinitrate | vNo-DILI-concern | **Resolved → label 0**, added back |
| Fosphenytoin sodium | vMost-DILI-concern | **Resolved → label 1**, added back |
| Varenicline tartrate | vLess-DILI-concern | **Resolved → label 1**, added back |
| Ceftizoxime sodium | Ambiguous-DILI-concern | Excluded — FDA itself cannot resolve |
| Fluvoxamine maleate | Ambiguous-DILI-concern | Excluded — FDA itself cannot resolve |
| Diethylenetriaminepentaacetic acid (DTPA) | not found under this name in DILIRank 2.0 | Excluded — no authoritative source found; source B also has this as an exact-duplicate SMILES row (label 1 vs 0), consistent with a data-entry error |

4/7 conflicts resolved using FDA ground truth and added back with the verified label. 3/7 remain excluded because even the FDA's own DILIRank classification is "Ambiguous" for that compound (Ceftizoxime, Fluvoxamine), or the compound could not be matched by name (DTPA) — in both cases there is no authoritative label to assign, so exclusion (rather than guessing) is the defensible choice.

## Cross-check against FDA DILIRank 2.0 (full dataset, not just the 7 conflicts)
Matched 281/2,080 compounds by canonical SMILES against `data/dilirank2_with_pubchem.csv`. Of 238 with a determinate (non-Ambiguous) FDA verdict: **221 agree, 17 disagree** (see `fda_crosscheck_disagreements.csv`). All 17 disagreements were corrected to the FDA label (e.g. Isotretinoin was labeled non-hepatotoxic in the merged sources despite carrying an FDA black-box liver warning — corrected to 1).

## Cross-check against FDA DILIst (second, independent FDA source)
Downloaded DILIst directly from FDA (`fda.gov/media/160597/download`, 1,279 drugs, 768 pos/511 neg — matches Thakkar et al. 2020 exactly). Fetched PubChem SMILES for 1,188/1,279 DILIst compounds (`data/dilist_with_pubchem.csv`) and matched 601/2,080 merged compounds by canonical SMILES.

- Agree with DILIst: 542
- **Disagree with DILIst: 59** (`dilist_crosscheck_disagreements.csv`)

**These 59 were NOT auto-corrected.** A third-source tie-break against DILIRank2 (`dilist_disagreements_with_dilirank2_thirdcheck.csv`) showed: of the 9 compounds where DILIRank2 had a determinate verdict, **DILIRank2 agreed with the original merged label 9/9 times and with DILIst 0/9 times** (10 more of the 59 were themselves "Ambiguous" in DILIRank2). This indicates the disagreement is a **methodological difference, not an error**: DILIst (Thakkar et al. 2020) requires concordance across FAERS + case registry + literature to call a drug positive — a stricter bar than DILIRank's FDA-labeling-based classification — so it reclassifies some DILIRank "vLess-DILI-concern" drugs (e.g. propranolol, diazepam, furosemide, amantadine, clonidine, bisoprolol, tolbutamide) as negative. Since the merged dataset's original labels already follow DILIRank-style classification (consistent with DILIRank2 in all checkable cases), the DILIst-only disagreements were left as-is.

## Total FDA verification coverage
636/2,080 compounds (30.6%) cross-checked against at least one authoritative FDA source (DILIRank2 or DILIst); 1,444 (69.4%) have no match in either FDA dataset and rely on the original source papers' curation.

## PaDEL extraction: 63/2080 initially dropped, root-caused and fixed
First PaDEL run only produced fingerprints for 2,017/2,080 compounds. The 63 "dropped" were NOT hard-to-parse molecules (initial suspects — Pt/Co complexes, dummy atoms — were all processed fine); they were simply **the last 63 rows of the file, in alphabetical-SMILES order** (an artifact of `groupby` sorting during the merge step), all silently un-processed.

Root cause isolated by re-running PaDEL on just the 63-row remainder: it completed in 0.83s with **0 output rows**, and removing only the first line fixed all 62 others. That first line — `OC[C@H]1OC2[SH-]->[Au+][O][C@@H]2[C@@H](O)[C@@H]1O` (MERGED_2017) — uses a non-standard dative-bond `->` SMILES notation. RDKit itself warns "bond type above 3 (17) is treated as unspecified" on this string and cannot generate an InChIKey for it. This single malformed line crashes PaDEL's underlying CDK file reader for the *entire remainder of the file*, which is why the original full run silently truncated at exactly line 2017 instead of throwing a visible error.

**Fixed properly, not dropped**: identified the compound as Aurothioglucose (PubChem CID 6104) and replaced its SMILES with PubChem's canonical form — `C([C@@H]1[C@H]([C@@H]([C@H]([C@H](O1)[S-])O)O)O)O.[Au+]` (same structure, standard ionic-pair notation instead of the dative-bond arrow). PaDEL processed it successfully. All 63 originally-missing compounds, including this one, now have valid PaDEL fingerprints — **0 compounds excluded for this reason**.

## Final merged dataset
`features/merged_dili_padel_fingerprints_16092_ml_ready.csv` — **2,080 unique compounds, all with full 16,092-bit PaDEL fingerprints**, no duplicate/internally-conflicting SMILES, 17 compounds corrected to FDA DILIRank2 label, 1 compound (Aurothioglucose) corrected to PubChem canonical SMILES. Label distribution: 1,243 positive / 837 negative. Filtered (variance-threshold) variant: `features/merged_dili_padel_fingerprints_filtered_ml_ready.csv` (7,747/16,092 bits retained).
