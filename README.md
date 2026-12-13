# A comparative study of feature selection techniques for efficient network intrusion detection in IoT systems

Ahmad Alawneh and Murat Koyuncu

**For the revised four-arm study, start with [revision/four_arm_study.py](revision/four_arm_study.py).** The original root-level scripts, requirements and summary describe the earlier ToN-IoT pipeline. Their outputs should not be used to reproduce the revised results.

## Study design

Eight classifiers were evaluated on two datasets for binary and multiclass detection. Each dataset used one outer holdout with identical input fingerprints kept together. Class proportions differed between partitions. The 128 evaluations are descriptive comparisons across configurations, not independent repetitions.

| Arm | Predictors | Hyperparameters |
| --- | --- | --- |
| A | All eligible | Baseline |
| B | All eligible | Selected by inner cross-validation |
| C | Top 20 by random forest | Baseline |
| D | Top 20 by random forest | Selected by inner cross-validation |

## Input files

Obtain the network data from the original providers under their terms. Place both CSVs beside the three Python scripts in `revision/`. The filenames below are literal local filenames expected by the scripts.

- [UNSW Canberra ToN-IoT](https://research.unsw.edu.au/projects/toniot-datasets) — save the network train/test CSV as `train_test_network (2).csv`.
- [Edge-IIoTset, IEEE DataPort](https://doi.org/10.21227/mbc1-1h68) — use `ML-EdgeIIoT-dataset.csv`.

## Windows PowerShell

From the repository root, run the following commands with Python 3.12 installed.

```powershell
cd revision
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe four_arm_study.py --phase status
```

Status checks local progress without training. Zero completed runs are expected in a fresh directory. The dependency versions reflect a Python 3.12 Linux startup check, not a recovered environment from the original experiments. Windows and full training were not tested in that check.

Run the following commands after adding the two input files. Keep both helper modules, `run_tuning.py` and `peerj_revision_run.py`, beside the entry point. They do not need separate execution.

```powershell
.\.venv\Scripts\python.exe four_arm_study.py --dataset ton --phase all
.\.venv\Scripts\python.exe four_arm_study.py --dataset edge --phase all
.\.venv\Scripts\python.exe four_arm_study.py --phase status
```

New outputs go to `revision/results/`. A complete run expects 300 inner validation records and 64 outer evaluations per dataset. Use a fresh working directory when changing inputs to avoid reusing previous results. Keep raw CSVs, virtual environments and local outputs out of commits.

## Archived results

[records](revision/records/) contains the study records. S1 lists the 128 outer evaluations. S2 and S3 report class and group counts. S4 and S5 contain class metrics and confusion matrices. S6 and S7 document tuning grids and selections. Recomputed_Metrics_128.csv contains the audit metrics keyed by dataset, task, classifier and arm.

This directory covers the primary four-arm comparison. The separate selector sweep and two-vCPU virtual-machine timing experiment are outside the scope of this entry point.
