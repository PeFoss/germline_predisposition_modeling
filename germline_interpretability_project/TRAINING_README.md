# Germline predisposition: 18-model ablation suite

Run every experiment from one entry point:

```bash
python run_all_models.py
```

Extract the whole project folder and run this command from that folder. Keep
`run_all_models.py` alongside the `germline_ablation/` package. The project keeps
the experiment procedure, default data paths, hyperparameters, model names, and
outputs of the standalone script. In this revision, the EHR task/instruction prefix
is removed: text starts directly with demographics, followed by chronological visits.

## Setup and paths

Python 3.10 or newer is required. Reuse the environment in which the original
training script runs. If dependencies are missing:

```bash
python -m pip install -r requirements.txt
```

Install the PyTorch build appropriate to your GPU environment. Model weights and
matching tokenizers are loaded from Hugging Face, or its existing local cache.
No real cohort data or pretrained weights are included in this project.

Edit `germline_ablation/config/settings.py` for default paths and hyperparameters.
The original path environment variables are supported:

| Variable | Input or destination |
| --- | --- |
| `MEDS_DATABASE_PATH` | MEDS subject database |
| `SURVEY_PATH` | Parquet with `person_id`, `llm_event_text` |
| `ENTRIES_PATH` | CSV with `s`, `gene_symbols`, `label` |
| `CANCER_PATIENTS_PATH` | Parquet with `person_id`, `condition_start_date` |
| `MEDREP_DIR` | MedRep resources directory |
| `OMOP_VOCAB_DIR` / `OMOP_CONCEPT_PATH` | OMOP vocabulary directory / CONCEPT file |
| `MEDREP_INDEX_PATH` | MedRep concept index CSV |
| `MEDREP_EMBEDDINGS_PATH` | MedRep representation matrix, with 768 columns |
| `MEDREP_LOOKUP_CACHE_PATH` | Derived OMOP-to-MedRep mapping cache |
| `OUTPUT_DIR` | Root directory for all trained models and results |

The default output directory is:
`/home/jupyter/germline_ablation_18_models_conditions_drugs_baseline`.
You can also pass `--output-dir /your/output/folder`.

## Why 18 models?

Two survey-only controls train on (1) cancer patients and (2) cancer + non-cancer
patients. Their inputs are unchanged across history modes, so each is trained once.

Each of the following eight EHR configurations is trained once with full
histories and once with pre-malignancy cancer histories: **2 + 8 × 2 = 18**.

| EHR configuration | EHR tables | Survey | Training cohort | MedRep projection |
| --- | --- | --- | --- | --- |
| Baseline | `condition`, `drug_exposure` | Yes | Cancer | No |
| Without survey | `condition`, `drug_exposure` | No | Cancer | No |
| Include non-cancer training | `condition`, `drug_exposure` | Yes | Cancer + non-cancer | No |
| With projection | `condition`, `drug_exposure` | Yes | Cancer | Trainable 768→768 |
| Medications only | `drug_exposure` | Yes | Cancer | No |
| Diagnoses only | `condition` | Yes | Cancer | No |
| Add measurements | `condition`, `drug_exposure`, `measurement` | Yes | Cancer | No |
| Add procedures | `condition`, `drug_exposure`, `procedure` | Yes | Cancer | No |

The exact definitions and descriptive folder names live in
`germline_ablation/config/experiments.py`. EHR runs retain the same fixed
person/demographic context as the standalone runner.

## Commands

Train the full suite:

```bash
python run_all_models.py
```

The suite starts with the full-history and pre-malignancy baselines, then runs
the cancer-only and mixed-cohort survey-only models, then the remaining
ablations. List configurations in training order without loading data, PyTorch,
or model weights:

```bash
python run_all_models.py --list-experiments
```

Skip matching completed experiments and restart incomplete ones:

```bash
python run_all_models.py --resume
```

Select one configuration (repeat `--experiment` to select several):

```bash
python run_all_models.py --experiment full_history/baseline__conditions_drugs__survey__train_cancer__no_projection
```

Other supported flags are `--epochs`, `--frozen-epochs`, `--train-batch-size`,
`--eval-batch-size`, `--workers`, `--seed`, `--device`, and
`--gradient-checkpointing`. `python run_all_models.py --help` lists them.
The equivalent module entry point is `python -m germline_ablation`.

## Where to change things

| Module or directory | Responsibility |
| --- | --- |
| `run_all_models.py` | Single-command entry point |
| `germline_ablation/cli.py` | Command-line arguments; lightweight listing |
| `germline_ablation/runner.py` | Sequence all runs, prepare inputs, skip completed runs |
| `germline_ablation/config/` | Paths, hyperparameters, genes, experiment matrix, run metadata |
| `germline_ablation/data/` | Labels, shared splits, cohort eligibility, MedRep lookup, EHR cutoff, token cache, datasets, collators |
| `germline_ablation/models/` | Unified classifier, projection, checkpoint saving and loading |
| `germline_ablation/training/` | Optimizers, loaders, two-stage training |
| `germline_ablation/evaluation/` | Prediction collection, cancer/non-cancer and per-gene metrics |
| `germline_ablation/reporting/` | Logs, comparison CSVs, scatter plots |
| `germline_ablation/utils/` | JSON writes, random seeds, source fingerprints |
| `tests/` | Synthetic integration and regression checks |

## Training and evaluation procedure

- Binary target: carriage of any of the original 28 genes. Their order is
  preserved in `config/constants.py`.
- All runs use the same eligible EHR+survey patients, including EHR-only runs,
  so removing a modality does not also change the patient population.
- Cancer and non-cancer patients are split independently into shared 70/15/15
  training/validation/test partitions. Mixed training uses only the non-cancer
  **training** fold. Holdouts never enter training.
- Default training is 15 epochs. During the first five, the backbones are
  frozen and the new layers start at a learning rate of `3e-4`. During the
  remaining ten, the active backbones are unfrozen and both the backbones and
  new layers start at `3e-5`. The learning rate decays within each stage. Each
  experiment starts from fresh pretrained weights.
- Survey-only models attention-pool survey hidden outputs with CLS as the
  query; CLS and padding are excluded from the keys/values.
- The optional MedRep alignment layer is a trainable 768→768 linear projection,
  initialized to identity. It trains during warmup and full fine-tuning. The
  survey soft-token adapter is retained in both projection ablations.
- Pre-malignancy EHR excludes cancer clinical events on or after the earliest
  `condition_start_date`, and undated clinical events. Non-cancer clinical
  histories and fixed demographic context are retained.
- **Surveys have no timestamps and remain unrestricted in time.** These are
  pre-malignancy EHR experiments, not fully time-censored multimodal inputs.
- The loss is weighted binary cross-entropy with a positive class weight of 20.
  Checkpoint selection uses cancer-validation PR-AUC only.
- Cancer and non-cancer validation/test metrics are reported separately.
  PR-AUC is average precision. Per-gene metrics compare carriers of that gene
  with patients whose full 28-gene vector is zero. Other-gene carriers are
  excluded from that gene's comparison.

## Outputs

All runs share one output root. Models live under `shared_survey_controls/`,
`full_history/`, or `pre_malignancy/`, with descriptive configuration subfolders.

Each model folder contains:

- `best_model.pt` and `last_model.pt` (full model weights).
- `config.json`, `metrics.json`, and `per_gene_metrics.csv`.
- `training.log`, `epoch_metrics.jsonl`, and
  `final_validation_and_test_metrics.log`.
- `predictions.npz` with cohort-specific test IDs, labels, logits, and gene labels.
- Active tokenizer folders and backbone configuration folders for reloading.

The root also contains:

| File or directory | Contents |
| --- | --- |
| `experiment_manifest.json` / `.csv` | All 18 configurations and model folder names |
| `split_assignments.csv` | Shared patient IDs, cohort, partition, label, and malignancy date |
| `split_gene_counts.csv` | Per-gene prevalence by cohort and partition |
| `cohort_metadata.json` | Eligibility, cutoff definitions, and input/source fingerprints |
| `comparison_metrics.csv` | All completed models × two evaluation cohorts × validation/test; 72 rows after the complete suite |
| `comparison_per_gene_metrics.csv` | The same comparisons for each of the 28 genes |
| `table_ablation_test_metrics.csv` | Held-out results for the four table configurations in each history mode |
| `plots/` | Four scatter plots: full/pre-malignancy × ROC-AUC/PR-AUC; each shows cancer/non-cancer test results |
| `_token_cache/` | Reusable CPU token caches; model weights are independently trained |

Comparison files update after each completed model. They contain matching
completed runs only, so an interrupted suite can have fewer rows.

## Resume and compatibility

`--resume` skips completed models with matching code, settings, runtime, and
input fingerprints. It restarts incomplete models from their beginning; it does
not restore an interrupted optimizer step. Only fully written runs receive a
`completed.json` marker.

The modular version fingerprints **all package source files**, rather than one
script. A run produced by the standalone script therefore has a different code
fingerprint. Keep those results and choose a new `--output-dir` for this version;
subsequent runs of this modular project can use `--resume` normally. The updated
5+10 epoch schedule also requires a new output folder when you have runs from
the previous schedule.

If a run fails in DataLoader multiprocessing with a shared-memory allocation
error, use `run_all_models_no_workers.py --resume` with the same output directory
and original training flags. It runs data loading in the main process while
retaining the requested settings for resume checks. It records effective loader
settings in `data_loader_runtime.json` for every model it starts. Completed runs
and cached tokens are reused; incomplete models restart from epoch 1. See the
main README for the complete recovery command. The recovery launcher is an
additional root entry point; it does not modify the fingerprinted training code.

Reload a saved model from Python, including a compatible standalone model folder:

```python
from germline_ablation.models.checkpoints import load_trained_model

model, tokenizers, configuration = load_trained_model(
    "/your/output/full_history/your_model_folder",
    device="cuda",
)
```

Reloading uses the saved weights, tokenizers, and backbone configurations; it
does not download another copy of the pretrained weights. Construct model inputs
using the saved tokenization and MedRep representation settings.

## Verification

The original training archive contains its training-specific `tests/` suite.
This interpretation bundle contains the new interpretability checks in `tests/`;
run those using the command in the main `README.md`. The training source modules
include the shared input-format, device-selection and external-Parquet
compatibility updates described in the main README.

Tests use generated cohort files and small randomly initialized BERT/ModernBERT
backbones with 768-dimensional outputs. They train all 18 configurations through
both stages, verify disjoint splits and temporal table filtering, check frozen-
backbone projection gradients and CLS-query masking, reload checkpoint predictions,
verify comparison outputs and the four plots, and confirm that `--resume` skips
completed runs. No real patient data, model downloads, or GPU are required.
They verify implementation behavior, not real-cohort predictive performance.

## Figure source data

Table-ablation figures save their exact source metric rows, scatter coordinates
and axis/marker settings under `OUTPUT/plots/plot_data/FIGURE_STEM/`.
`OUTPUT/plots/plot_data_index.csv` links each figure to its data.

### Device selection

Both runners accept `--device auto`, `--device cuda`, `--device cuda:0` (or another visible GPU index), and `--device cpu`. Automatic/index-free CUDA selections are resolved to the current visible GPU's explicit index before activation.

### External Parquet dates

The shared reader handles unavailable BigQuery `dbdate`/`dbtime` pandas dtype
metadata by retrying with Arrow's physical values. It preserves column selection
and leaves source files untouched. Malignancy-date parsing and missing-date
validation still run before any model is fitted. See the main README for details.
