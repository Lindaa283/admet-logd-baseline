# Does the logD model transfer to SAMPL7?

The descriptor SVR had lower error on the original scaffold test. On the 22 SAMPL7 compounds, the calibrated cLogP baseline had lower error. Both models used the same saved weights as the original evaluation.

| Evaluation set | Compounds | SVR RMSE | Baseline RMSE | SVR MAE | Baseline MAE |
|---|---:|---:|---:|---:|---:|
| Original scaffold test | 420 | 0.809 | 1.099 | 0.609 | 0.919 |
| SAMPL7 external panel | 22 | 1.230 | 0.987 | 1.020 | 0.819 |

Errors are in logD units. On SAMPL7 the SVR had smaller absolute error on 10 of 22 compounds. Its largest absolute error was on SM40, where it underestimated the measurement by 2.22 log units. The median nearest-training ECFP4 Tanimoto similarity was 0.310. These are descriptive results for one small panel of related molecules. Its size, chemical composition and mix of measurement methods limit conclusions about other datasets. This retrospective evaluation uses previously published measurements.

## What was checked

The source structure and measurement tables each contain SM25 through SM46 once. Molecules were joined by ID and processed with the original project's structure standardisation. The first InChIKey block was compared with all 4,200 curated original compounds, including validation and test structures. All 22 external molecules had distinct connectivity keys and none overlapped. Similarity was computed against the 3,360 training structures only.

The inference script checked both estimator hashes, the curated-data and training-partition hashes, and the relevant curation, configuration, modelling, descriptor and similarity code against the original freeze manifest. The models were applied directly with no fitting, model selection or calibration on SAMPL7. The comparator is the original training-calibrated Crippen cLogP model. The observed endpoint is octanol–water logD at pH 7.4.

## Check the result

[Per-compound predictions and errors](predictions.csv) · [Full-precision summary](metrics.json) · [Scoring script](sampl7_validation.py)

From the repository root, recompute the aggregate metrics from the published CSV with standard Python.

```sh
python external/sampl7/check_metrics.py
```

To rerun molecular inference in the original environment with the frozen models and original data available, use the following command. The source CSVs are downloaded and checked against their Git blob IDs. An existing cache with matching files works offline. The output directory is separate from the published table.

```sh
python external/sampl7/sampl7_validation.py --repo . --cache sampl7_cache --out sampl7_rerun
```

The public repository omits the original fitted model binaries and training data. A fresh checkout can run the standard-Python score check immediately. Recreating weights for inference requires the original training procedure and package versions. The inference script requires matching artifact hashes.

## Sources

- SAMPL7 organizers and the Ballatore lab at UC San Diego. [Input structures](https://github.com/samplchallenges/SAMPL7/blob/56c855eb7b95c1aef968285c4f2e9fdc54352182/physical_property/SAMPL7_molecule_ID_and_SMILES.csv) · [Experimental measurements](https://github.com/samplchallenges/SAMPL7/blob/56c855eb7b95c1aef968285c4f2e9fdc54352182/physical_property/experimental_data/Experimental_Properties_of_SAMPL7_Compounds.csv) · [Assay methods and challenge description](https://github.com/samplchallenges/SAMPL7/blob/56c855eb7b95c1aef968285c4f2e9fdc54352182/physical_property/README.md)
- Original logD project. [Freeze manifest](../../results/freeze_manifest.json) · [Original scaffold results](../../results/test_scaffold.json)

The external analysis and documentation were prepared with AI assistance.
