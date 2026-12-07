# Supplementary workbook crosswalk

The 68 worksheets are listed in the tab order of the submitted `NephroTox_Supplementary_Data.xlsx`, one worksheet per row. The [modeling cohort CSV](source/data/NephroTox_Modeling_Data.csv) contains 1,673 compounds (1,338 development and 335 held-out test). The [input provenance record](source/data/input_provenance.json) links this cohort to the archived run. Join compound records by compound ID. The Data5 and Data6 probability columns use archive model IDs such as `maccs166__rf`.

The submitted supplementary workbook has SHA-256 `e619c2642ba09e171b119895973379b23f28ffd48c4fb93097cf6f916e21dc81`. The workbook hashes in the input provenance record identify the original fitting input and the workbook distributed in an earlier release.

## Compound data and predictions

| Worksheet | Source or related record | Contents and join keys |
|---|---|---|
| Data1 Modeling Dataset | [Modeling CSV](source/data/NephroTox_Modeling_Data.csv), [modeling data](reference/modeling_data.csv), [split assignments](reference/split_assignments.csv), [split payload](reference/split_payload.json) | The first 12 columns contain the input CSV fields in the same order, with workbook display names. The final three give the partition, validation fold and structure-group ID. Held-out rows have a blank validation fold. |
| Data2 Compound Sources | Submitted workbook, [modeling CSV](source/data/NephroTox_Modeling_Data.csv) | Compound IDs, names and labels match the modeling CSV. The workbook supplies the source or lookup database and latest retrieval or verification date for each compound. |
| Data3 Cluster Assignment | Submitted workbook, [Morgan fingerprints](reference/features/morgan2048.npz), TableS6A and TableS6B | The workbook supplies cluster assignments and t-SNE coordinates for 842 positive compounds. Given those assignments, the archived fingerprints reproduce mean within-cluster similarities and the four representative compounds. |
| Data4 Compound Descriptors | [RDKit descriptor matrix](reference/features/rdkit166.npz), [descriptor order](source/configs/rdkit_descriptors_166.txt) | One row per compound (1,673). After the compound ID, name, PubChem CID, label and parent isomeric SMILES, the seven columns are `ALogP`, `nAR`, `nHAcc`, `nHDon`, `nRotB`, `TPSA` and `MW`. They correspond, in order, to `MolLogP`, `NumAromaticRings`, `NumHAcceptors`, `NumHDonors`, `NumRotatableBonds`, `TPSA` and `MolWt` in the archive. |
| Data5 OOF Probabilities | [Development out-of-fold predictions](reference/modeling/reports/oof_predictions.csv) | One row per development compound (1,338). Each of the 43 model columns gives the positive-class probability from the fold in which that compound was held out. The worksheet's `cv validation fold` identifies that fold. |
| Data6 Test Probabilities | [Held-out test predictions](reference/modeling/reports/test_predictions.csv) | One row per test compound (335). Each of the 43 model columns gives the positive-class probability from the final model fitted on the development set. The `cv validation fold` column is blank. |
| Data7 MACCS SHAP OOF | Data5, [explanation code](source/src/nephrotox/modeling_explain.py) | Base probability, predicted probability and SHAP contributions for 166 MACCS keys from `maccs166__rf` for each of the 1,338 development compounds. Join to Data5 by compound ID and validation fold. |
| Data8 MACCS SHAP Test | Data6, [final MACCS–RF](reference/modeling/maccs166__rf/model.joblib), [MACCS features](reference/features/maccs166.npz), [explanation code](source/src/nephrotox/modeling_explain.py) | Base probability, predicted probability and 166 MACCS contributions for each of the 335 held-out compounds. The final forest and archived features reproduce the contributions. Join to Data6 by compound ID. This sheet records fold 0. |
| Data9 Descriptor SHAP OOF | Data5, [explanation code](source/src/nephrotox/modeling_explain.py) | Base probability, predicted probability and SHAP contributions for 166 RDKit descriptors from `rdkit166__rf` for each of the 1,338 development compounds. Join to Data5 by compound ID and validation fold. |
| Data10 Descriptor SHAP Test | Data6, [final descriptor–RF](reference/modeling/rdkit166__rf/model.joblib), [descriptor features](reference/features/rdkit166.npz), [explanation code](source/src/nephrotox/modeling_explain.py) | Base probability, predicted probability and 166 RDKit descriptor contributions for each of the 335 held-out compounds. The final forest and archived features reproduce the contributions. Join to Data6 by compound ID. This sheet records fold 0. |

To reproduce the probability block of Data5 or Data6 from its CSV, pivot `probability` by `compound_id` (rows) and `model_id` (columns). In Excel, columns A–G contain metadata and model probabilities start in column H. In `reference/modeling/<model_id>/predictions.npz`, use `development_index` or `test_index` to align the full `compound_id` array with the corresponding partition's probabilities. The archive includes seed-specific probabilities where applicable.

For the development SHAP tables (Data7 and Data9), the archive supplies fold assignments, OOF predictions and fit metadata. For each compound, the base probability plus its 166 workbook contributions reproduces the OOF probability. Independently regenerating those individual contributions requires the fitted outer-fold forests, which are absent from this release. The final forests used for Data8 and Data10 are included.

### Verify the Data5 and Data6 probabilities

The [archived release](https://github.com/ruiqiuzhang/NephroTox-Model/tree/4057be7a2934171cd3526fad1853b3cf3e0c3e4b) has a checksum manifest that includes the guide as it stood in that release. Run `python verify_release.py` in that snapshot to verify its files. Its optional `--workbook` check uses earlier tab names. The example below checks the submitted workbook directly.

Run the following Python example from the complete repository root with the modeling dependencies installed. Set `workbook` to the submitted XLSX path. It reads both worksheets, aligns compound IDs and model IDs, and uses the archived verifier's absolute tolerance of `1e-12`.

```python
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

workbook = Path("../Supplementary Material/NephroTox_Supplementary_Data.xlsx")
reports = Path("reference/modeling/reports")
tables = [
    ("Data5 OOF Probabilities", "oof_predictions.csv", 1338),
    ("Data6 Test Probabilities", "test_predictions.csv", 335),
]
for sheet, filename, n in tables:
    data = pd.read_excel(workbook, sheet_name=sheet)
    observed = data.iloc[:, 7:].set_axis(data["compound id"], axis="index")
    archived = pd.read_csv(reports / filename, float_precision="round_trip")
    expected = archived.pivot(index="compound_id", columns="model_id", values="probability")
    if observed.shape != (n, 43) or expected.shape != (n, 43):
        raise ValueError(f"Unexpected number of compounds or models in {sheet}")
    observed = observed.sort_index().sort_index(axis=1)
    expected = expected.sort_index().sort_index(axis=1)
    if observed.isna().any().any() or expected.isna().any().any():
        raise ValueError(f"Missing probabilities in {sheet}")
    assert_frame_equal(observed, expected, check_names=False, check_dtype=False,
                       check_exact=False, atol=1e-12, rtol=0)
    print(f"{sheet}: {observed.size:,} probabilities matched")
```

## Supplementary tables

| Worksheet | Source or related record | Contents and join keys |
|---|---|---|
| TableS1A Candidate Design | `source/configs/model_candidate_parameters.csv`, `source/configs/model_search_spaces.json`, `reference/modeling/protocol.json` | The 180 candidate entries describe the available design across 43 model IDs. No candidate search was executed in the reported run. |
| TableS1B Fixed Models | [Fixed parameters](source/configs/original_fixed_parameters.json), per-model `configuration_lock.json` | One fixed configuration for each of the 43 model IDs, with algorithm, representation, role and parameter values. |
| TableS1C Fit Parameters | [Protocol](reference/modeling/protocol.json), per-fit `fit_metadata.json` | Training sample count, parameters, execution seeds and controls for 473 fits. Each model ID has ten outer-fold fits and one full-development fit. Join by model ID and fit scope. |
| TableS2A Graph Configs | [Graph implementation](source/src/nephrotox/modeling_graph.py), `reference/modeling/graph__<architecture>/final_fit/fit_metadata.json` | One configuration per graph model, including feature dimensions, ensemble seeds, training settings, epoch selection and prediction aggregation. |
| TableS2B Graph Features | [Graph feature schema](source/configs/graph_feature_schema.json) | Ordered definitions for 221 atom and 33 bond features. Match on feature family and zero-based column index. |
| TableS3A Fold Metrics | [Per-fold metrics](reference/modeling/reports/perfold_metrics.csv) | Performance by model ID and outer fold (43 models × 10 folds). |
| TableS3B Calibration | [Calibration bins](reference/modeling/reports/calibration_bins.csv) | Bin boundaries, compound count, mean probability and observed positive fraction by model ID, partition and bin. |
| TableS3C Classification Errors | Data5, Data6, TableS11C, [applicability-domain code](source/src/nephrotox/modeling_reliability.py) | False-positive and false-negative predictions by model ID, partition and compound ID. The archived probabilities identify the errors. The fixed split and Morgan fingerprints reproduce the domain thresholds, nearest references and membership flags. |
| TableS4A Graph Performance | [Model summary](reference/modeling/reports/model_summary.csv) | Development OOF and test metrics for the three graph models. Match by model ID and partition. |
| TableS4B Paired AUC | [Paired comparisons](reference/modeling/reports/paired_auc.csv) | Paired bootstrap comparisons on the held-out test set. Join by the ordered model pair and metric. |
| TableS5A Descriptor Stats | Data4, [full-precision RDKit descriptors](reference/features/rdkit166.npz) | Summary statistics for the seven descriptors by label. Use the full-precision matrix for the reported distinct-value counts. Excel rounding merges some values of `ALogP`, `TPSA` and `MW`. |
| TableS5B Descriptor Tests | Data4, [full-precision RDKit descriptor matrix](reference/features/rdkit166.npz) | Positive-versus-reference Mann–Whitney U statistics, rank-biserial effects and Benjamini–Hochberg-adjusted p-values for seven descriptors. Use the archived matrix for the rank tests. Rounding in Data4 changes some ties for `ALogP`, `TPSA` and `MW`. |
| TableS5C Descriptor Extrema | Data4, [full-precision RDKit descriptors](reference/features/rdkit166.npz) | One reported compound and observed value per descriptor and tail. Multiple compounds can share the same minimum or maximum. |
| TableS6A Clusters | Data3, [Morgan fingerprints](reference/features/morgan2048.npz) | Cluster sizes, representative IDs and pairwise within-cluster similarity statistics for the groups in Data3. |
| TableS6B Representatives | Data3, [Morgan fingerprints](reference/features/morgan2048.npz) | One representative per cluster, with its mean within-cluster similarity and a flag for agreement with the optimization medoid. The cluster assignments and fingerprints identify the compound with the highest mean similarity in each group. |
| TableS6C K Evaluation | Submitted workbook, TableS6D, [Morgan fingerprints](reference/features/morgan2048.npz) | Objectives, silhouettes, sizes and stability for candidate cluster counts. The selection flag identifies the four-cluster solution used in Data3. The automatic recommendation flag is set at seven clusters. |
| TableS6D Multistart | Submitted workbook, [Morgan fingerprints](reference/features/morgan2048.npz) | The workbook records seeds, iterations, convergence flags and medoids for 90 starts. The medoid IDs and fingerprints allow the objective and agreement with the best run to be checked. |
| TableS6E Subsample | Submitted workbook, Data3, [Morgan fingerprints](reference/features/morgan2048.npz) | For each of 20 replicates, the recorded sampling seed and medoid IDs allow the subset objective and clustering agreement to be checked against the fingerprints and full-data assignment. |
| TableS6F Identical Fingerprints | Submitted workbook, [Morgan fingerprints](reference/features/morgan2048.npz), Data1 | The two positive-compound pairs with identical Morgan fingerprints can be identified from the archived matrix and labels. The workbook records how each pair was handled. |
| TableS7A Conventional | `reference/modeling/reports/model_summary.csv`, `reference/modeling/reports/primary_selection.json` | One row per main conventional or DNN model (25 rows). Development fold summaries and held-out test metrics are separate columns. Join by model ID. The selection record identifies the primary model and its unweighted ten-fold criterion. |
| TableS7B All Performance | `reference/modeling/reports/model_summary.csv` | One row per model ID and partition (43 models × 2 partitions). |
| TableS7C Binary Count | [Paired binary/count comparisons](validation/paired_binary_count.csv), [export script](source/scripts/export_binary_count_tables.py) | Join by binary model ID, count model ID and partition (15 pairs per partition). Differences are count minus binary. The paired bootstrap intervals and Holm-adjusted p-values refer to ROC-AUC. |
| TableS8A Model Cost | [Inference benchmark](reference/modeling/benchmarks/runtime_benchmark.csv), [recorded runtime](reference/modeling/reports/runtime_summary.csv), TableS1B | Final fit time, model size and load time, and repeated batch and single-compound inference timings for each model ID. TableS1B supplies the display label. |
| TableS8B Feature Cost | [Feature benchmark](reference/modeling/benchmarks/feature_benchmark.csv) | Feature-computation time by representation, including compound counts, repeats and time per compound. |
| TableS8C Inference Repeats | [Inference measurements](reference/modeling/benchmarks/runtime_measurements.csv), [model lock](reference/modeling/model_lock.json) | Individual batch and single-compound timings, with model ID, measurement type, repeat, compound ID where applicable, and SHA-256 of the final model file. |
| TableS8D Feature Repeats | [Feature measurements](reference/modeling/benchmarks/feature_measurements.csv), [graph benchmark record](reference/modeling/benchmarks/graph_feature_benchmark.json) | Individual feature timings by representation and repeat. For numeric features the worksheet records whether the result matched the frozen matrix. For graph tensors the archive checks schema and agreement of the numeric SHA-256 across three repeats. |
| TableS8E Inference Summary | [Inference benchmark](reference/modeling/benchmarks/runtime_benchmark.csv) | Repeated batch and single-compound inference summarized for each model ID, including repeat counts and timing statistics. |
| TableS8F Recorded Runtime | [Recorded runtime](reference/modeling/reports/runtime_summary.csv) | Fit and test-inference times recorded during the modeling run, with file size, thread count and timing scope for each model ID. |
| TableS9A Selected Epochs | `reference/modeling/<model_id>/outer_<NN>/refit/fit_metadata.json`, `reference/modeling/<model_id>/metadata.json` | Selected epoch and stopping information for three seeds in 121 neural fits (363 rows). Each path is relative to `reference/modeling/`. The SHA-256 covers the cited file, including the model-level `metadata.json` for full-development fits. |
| TableS9B Neural Curves | Submitted workbook, fit records identified in TableS9A | Per-epoch training and validation records. Identify a row by model ID, fit scope, seed, `phase` and epoch. |
| TableS9C MLP Quality | Per-row metadata path and SHA-256 in the worksheet | Fit diagnostics for 88 MLP fits, including iteration budget, recorded warnings, early stopping and loss history checks. Match by model ID and fit scope. |
| TableS9D MLP Summary | TableS9C | Fit diagnostics summarized for eight MLP models, including iteration limits, warnings and the full-development fit. |
| TableS9E Seed Stability | `reference/modeling/<model_id>/predictions.npz` | Seed-specific and ensemble ROC-AUC by model ID and partition for 11 neural models. The archive provides seed and ensemble probability arrays for both partitions. |
| TableS9F Parameter Groups | [Fixed parameters](source/configs/original_fixed_parameters.json), TableS1B | Groups of models sharing a complete parameter set. Each row identifies the algorithm, members, representations and parameters. |
| TableS9G MLP Histories | Submitted workbook, fit records identified in TableS9C | Training loss and available native validation accuracy by MLP model ID, fit scope, seed and epoch. |
| TableS10A Graph Cases | Data5, [case selection code](source/src/nephrotox/modeling_explain.py) | Of the six development OOF cases, four were selected by MACCS–RF classification outcome and two by disagreement among graph models (one per label). Each row identifies the selection rule and compound ID. |
| TableS10B Graph Probabilities | TableS10A, per-model `predictions.npz`, [graph explanation code](source/src/nephrotox/modeling_explain.py) | Ensemble and member probabilities from fold-model inference on one compound at a time. Join by graph model ID and compound ID. Archived batch probabilities can differ slightly from these single-compound results. |
| TableS10C Bond Occlusion | TableS10A, TableS10B, [graph explanation code](source/src/nephrotox/modeling_explain.py) | Original and occluded probabilities and their difference for each graph model, compound ID and bond index. The workbook supplies the fold-model occlusion outputs. Recomputing them requires the corresponding outer-fold weights. |
| TableS10D Bond Correlations | TableS10C | Spearman correlations of bond-level probability changes for each ordered graph-model pair, reported for each case and for all cases pooled. |
| TableS11A Thresholds | [Applicability-domain code](source/src/nephrotox/modeling_reliability.py) | Reference-set fifth-percentile thresholds for maximum and mean-five Morgan Tanimoto similarity, for each development fold and the test partition. |
| TableS11B Development Neighbors | Submitted workbook, [applicability-domain code](source/src/nephrotox/modeling_reliability.py) | Nearest other development compound, maximum similarity and mean similarity to the five nearest development neighbors for each development compound. Self-matches are excluded. |
| TableS11C AD Compounds | TableS11A, [applicability-domain code](source/src/nephrotox/modeling_reliability.py) | Compound ID, partition, fold, nearest reference compound, similarities, applicable cutoffs and flags for membership in the applicability domain. |
| TableS11D AD Performance | TableS11C, Data5, Data6 | Performance by model ID, partition, domain definition and stratum. The maximum-similarity strata use boundaries of 0, 0.25, 0.50, 0.75 and 1. Bootstrap intervals and valid replicate counts are provided for selected strata. |
| TableS11E Four Bins | TableS11F | Held-out ROC-AUC, balanced accuracy and label counts for `maccs166__rf` and `rdkit166__rf`, grouped by maximum Morgan Tanimoto similarity to the development set. The four bins use boundaries of 0, 0.30, 0.50, 0.70 and 1. |
| TableS11F Bin Observations | Data6, TableS11C | Test compound ID, label, probability, maximum similarity and TableS11E bin index. Each of the two random forests has one row per test compound. |
| TableS11G Group Bootstrap | [Group bootstrap intervals](reference/modeling/reports/group_bootstrap_ci.csv) | Structure-group bootstrap estimates, interval bounds, and requested and valid replicate counts. Match by model ID, partition and metric. |
| TableS12A Label Pairs | Submitted workbook, [pair selection code](source/src/nephrotox/modeling_reliability.py) | Pairs of structurally similar compounds with opposite labels, with the two compound IDs, Tanimoto similarity and selection threshold. |
| TableS12B Pair Predictions | TableS12A, Data5, Data6 | Probabilities and their difference for both members of each pair, with the prediction source for each compound. Join by model ID and the positive and reference-negative IDs. |
| TableS12C Endpoint Metrics | TableS12A, TableS12B | Performance by model ID and partition on unique compounds appearing in the pairs. Within each partition a compound is counted once. |
| TableS13A Native Alerts | Submitted workbook, [alert matching code](source/src/nephrotox/structural_alerts.py) | Catalog, alert ID and name, definition SHA-256, support and association statistics in the development set. Join to TableS13B by alert ID. |
| TableS13B Native Hits | TableS13A, [alert matching code](source/src/nephrotox/structural_alerts.py) | Development compound hits by alert ID and compound ID, with the matched atom indices and match details. |
| TableS13C MACCS Associations | Submitted workbook, [MACCS association code](source/src/nephrotox/modeling_reliability.py) | Associations of 166 MACCS keys with development-set labels, including counts by label, odds ratios, Fisher p-values and adjusted q-values. |
| TableS14A Feature Importance | Data7–Data10, [permutation importance code](source/src/nephrotox/modeling_explain.py) | Global SHAP summaries for the MACCS and descriptor random forests, development importance ranks, and the held-out ROC-AUC drop under feature permutation. Match by model ID and feature column. |
| TableS14B MACCS Mapping | [MACCS key labels](source/configs/maccs_key_labels.json), [key definition code](source/src/nephrotox/modeling_explain.py) | Mapping from each MACCS key to its zero-based feature column, display labels, SMARTS where applicable, and match-count condition. |
| TableS14C Local Bit Off | Submitted workbook, [bit-off calculation](source/src/nephrotox/modeling_explain.py) | Change in MACCS–RF probability when an active input bit is turned off. Rows identify the compound, fold, key and matched atoms. Recomputing the perturbed probability requires the corresponding outer-fold forest. |
| TableS14D Local Atoms | TableS14C, [atom mapping code](source/src/nephrotox/modeling_explain.py) | Atom sensitivities by compound ID, atom index and fold. Each mapped bit's probability drop is shared equally among its matched atoms and summed per atom. |
| TableS14E Fold Importance | Data7, Data9 | Mean absolute SHAP contribution in each development validation fold, by model ID and feature column, with the validation sample count. |
| TableS14F Fold Stability | TableS14E | Spearman correlations of fold-specific feature importance rankings for each model ID and ordered fold pair. |
