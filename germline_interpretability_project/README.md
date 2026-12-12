# Interpretability for the two baseline models

Run all requested tests for the **full-history** and **pre-malignancy**
conditions + medications + survey baselines with one Python command:

```bash
python run_all_interpretability.py --training-output-dir /path/to/training_output
```

Run from this extracted project folder. If your training output is at the original
default path, `python run_all_interpretability.py` is sufficient. The default output
is `TRAINING_OUTPUT_DIR/interpretability_baselines_genes_ci/`.

The `germline_ablation/` training package and `run_all_models.py` are included,
so training and interpretation share the same input builder. **Use this updated
project for training:** the EHR text now starts directly with demographics,
followed by visits. The former task/instruction prefix is removed. Tokenizer
special tokens such as CLS are still added normally. Interpretation does not
retrain models. See `TRAINING_README.md` for the training workflow.

## Add the new reports to existing results without rerunning IG or LOO

If attribution results are already saved, run:

```bash
python run_saved_interpretability_reports.py \
  --input-dir /home/jupyter/workspace/data_bucket/saved_models/interpretability \
  --output-dir /home/jupyter/workspace/data_bucket/saved_models/interpretability_consensus
```

This reads the existing attention, IG and LOO summary CSVs and saved per-gene
summary CSVs. It writes the new top-50 intersections, rank heatmaps and updated
three-method comparisons for each available full/pre-malignancy and
cancer/non-cancer group. It needs no model inference, GPU, MEDS database,
Captum or Parquet reads. Input files and model checkpoints are never modified.
The report folder is separate, so old outputs cannot be mistaken for newly
computed analyses. Groups lacking one of the three summaries and genes lacking
a saved summary are explicitly listed in `report_summary.json`; no results are
invented for them. `consensus_index.csv` links every directional result, and
`consensus_features.csv` combines the final intersections across groups/genes.
`report_inputs.csv` records source CSV paths and hashes. This reports-only mode
does not copy or generate prediction-group enrichment files.

## Directional top 50 consensus

The new `feature_consensus` test runs by default for both history models,
both cohorts, and every gene report:

1. Rank concepts by **positive signed mean IG** and take up to 50; independently
   rank positive signed mean LOO and take up to 50. Intersect the two lists.
2. Repeat separately for negative means, selecting the **50 most negative** IG
   and LOO means and intersecting those lists.
3. Intersect each directional IG/LOO overlap with the **top 50 mean attention**
   concepts. Attention is unsigned and uses the same list for both directions.

These use signed equal-patient means, **not** mean absolute attributions. The
rank-correlation heatmap still uses absolute patient effect magnitudes for IG
and LOO; that heatmap answers a different question. A concept with opposite IG
and LOO signs cannot enter a directional consensus. Zeros and missing/nonfinite
IG/LOO means enter neither sign. Fewer than 50 available concepts or an empty
intersection is reported directly; cutoffs are never relaxed to fill a plot.

Exact ties are resolved by ascending MedRep row ID, with at most 50 selected
per method/direction. Existing support flags and confidence intervals are kept;
there is no additional significance/support filter. For gene reports, ranking
uses the gene carriers' summaries over the existing cohort candidate universe.
This is descriptive agreement of three rankings, not an independent statistical
test. Change the cutoff explicitly with `--consensus-top`; its default is 50 and
does not depend on `--plot-top` (20 for the existing attribution figures).

Each group's `consensus/` folder, and each `per_gene/GENE/consensus/`, contains:

- `candidate_rankings.csv`: all candidates, scores, CIs, support and selection ranks/flags.
- `ig_loo_positive_top50.csv` and `ig_loo_negative_top50.csv`: the first intersections.
- `consensus_positive_top50.csv` and `consensus_negative_top50.csv`: the final three-method intersections.
- `consensus_positive_top50.png` and `consensus_negative_top50.png`: selection-rank heatmaps of the final lists.
- `consensus_metadata.json` and figure-specific `plot_data/`: definitions, counts, tie policy and exact plotted tables.

**Prediction-group enrichment has been removed** from the method choices,
runner, feature comparison tables and rank-correlation heatmap. Representation
cluster enrichment remains: those groups are based on learned representations,
not on a positive/negative prediction threshold. The prediction-threshold option
only remains for descriptive prediction flags and cluster composition counts;
it cannot change the new consensus lists or representation-cluster membership.

## Setup

### Resume and compatibility

This release changes interpretability methods and source signatures. For older
saved outputs, use the reports-only command above; do not bypass the normal
`--resume` signature checks. For new inference runs, use a new `--output-dir`.
The training package and input construction are unchanged, so the existing
trained models can be loaded without retraining.

The standard runner now includes the empty-numeric-summary and signed-ranking
fixes. Unsupported gene means remain missing rather than being changed to zero.
`run_all_interpretability_recover.py --resume` is still available for interrupted
runs made with this same version and identical analysis options. It checks
saved outputs before reusing complete forward/attention, LOO and IG stages;
missing or incomplete stages are recomputed, and decisions are recorded in
`recovery_runtime.json`. It also checks UMAP before expensive preparation.

### Install dependencies

Use your existing working Python environment, or install missing dependencies:

```bash
python -m pip install -r requirements.txt
```

Python 3.10+ is required. Install the PyTorch build appropriate to your GPU.
UMAP requires `umap-learn`; the runner computes both UMAP and t-SNE by default.
The first UMAP invocation can take additional time to compile its numerical code.
No real patient data or trained model weights are included.

## Which models and patients?

The runner loads `best_model.pt` from these two folders inside the training root:

- `full_history/baseline__conditions_drugs__survey__train_cancer__no_projection/`
- `pre_malignancy/baseline__conditions_drugs__survey__train_cancer__no_projection/`

Both use `condition` + `drug_exposure`, surveys, cancer-only training, and no
MedRep alignment projection. Their saved settings and cohort signatures are
checked before analysis. Use `--checkpoint last_model.pt` if you explicitly want
the last-epoch models instead of the cancer-validation-PR-AUC-selected models.

The saved `split_assignments.csv` determines the analysis patients; splits are
**never regenerated**. Cancer and non-cancer results are reported separately.
By default, up to **1,000 validation patients per cohort** are sampled with a fixed
seed, and those same patient IDs are used for both baseline models and every
analysis. Set `--sample-size 0` to analyze every saved validation patient, or
`--split test` to analyze saved test holdouts instead. Training patients are excluded.

Every analysis runs for all four model/cohort combinations by default:

| Baseline model | Cancer holdouts | Non-cancer holdouts |
| --- | --- | --- |
| Full history | Full retained EHR | Full retained EHR |
| Pre-malignancy | EHR before first malignancy | Full retained EHR; no malignancy cutoff exists |

Per-gene attention, leave-one-out and IG reports (including distribution and IG
position plots) follow these same four groups. A gene with no carriers receives
a status report rather than an estimated attribution. `--cohorts` or `--methods`
can explicitly restrict this default coverage.

For each model/cohort, the feature universe is the **1,000 retained MedRep concepts
present in the most distinct analyzed patients**, after that model's temporal
filtering and token truncation. Ties use occurrence count, then MedRep row ID.
Attention, LOO, IG and their consensus use this same feature universe. If fewer than 1,000
concepts are present, every available concept is analyzed. Feature universes can
differ between full and pre-malignancy records; missing features are left missing
in the cross-model comparison, not assigned an artificial zero attribution.

**Pre-malignancy applies to clinical EHR only.** Surveys have no event timestamps
and remain unrestricted. Fixed demographic context is retained, exactly as in
training. Measurements/procedures are absent from these baseline EHR tables.

## The analyses

| Test | Calculation and outputs |
| --- | --- |
| Final-pool attention | Head-averaged attention at each retained MedRep occurrence, multiplied by that patient's valid non-CLS pooling-key count. A score of 1 is uniform attention. Average within each patient/concept, then give patients equal weight. Plot top-20 means with 95% patient bootstrap intervals, every occurrence score and one x tick per concept. |
| Leave-one-out effects | Mask **all occurrences** of one selected concept in a patient, keeping absolute positions and other context fixed. Score = full logit minus masked logit; positive values support a positive prediction. Plot the top 20 positive and top 20 negative mean effects as **mean diamonds with 95% confidence whiskers and every patient-level effect** overlaid. No per-patient token cap or global ablation cap is imposed. |
| Integrated gradients | `captum.attr.IntegratedGradients` with Gauss-Legendre integration from zero MedRep vectors to observed vectors, attributing the binary logit while survey/text/masks/positions stay fixed. Sum embedding dimensions and repeated occurrences to obtain patient–concept effects. Patient bootstrap intervals, completeness diagnostics and positive/negative point-and-whisker plots are saved. |
| Directional top-50 consensus | Intersect top-50 positive IG and LOO means, then filter by top-50 attention; repeat for the most negative IG and LOO means. Save both intersection stages, ranks, support, CIs and two rank heatmaps, globally and per gene. |
| Representation clustering | Extract final backbone hidden outputs and attention-pooled representations. L2-normalize the selected patient representation, apply PCA (up to 50 dimensions), and fit KMeans in that higher-dimensional space. Display the same groups in **both UMAP and t-SNE**, colored by cluster, prediction, and true label. Test token enrichment for every cluster versus the rest. |
| Input-source attention | Three bars compare mean attention per survey soft token, MedRep token and ordinary EHR token. Overlay every patient and 95% patient bootstrap intervals. Companion plots show uniform-normalized attention and total attention mass. |
| Attention over time | Use the actual visit dates rendered into each trained input. Average scores within each patient/time bin, then equally across patients. Save calendar-year and relative-time curves; cancer time is relative to first malignancy, and non-cancer time to each patient's latest retained dated visit. |

### Attention axis and individual values

`attention_top20_ymin1.png` starts its y-axis at **1**, as requested. Values below
1 are explicitly marked at the lower boundary. `attention_top20_full_range.png`
shows their true coordinates as well, so the axis restriction does not hide their
magnitudes. All occurrence-level scores remain in Parquet. No individual scores
are subsampled in either plot for the displayed concepts.

Attention bars are now **equal-patient means**: repeated occurrences are averaged within each patient/concept first. The old occurrence-weighted estimate is retained as `attention_occurrence_mean` in the CSV. Gray dots still show every occurrence. LOO/IG use one effect per patient/concept, with no bars: diamonds show the mean and whiskers show the interval. All three summaries condition on the concept being present; absent concepts are not assigned zero effects.

### Patient distributions and IG across sequence positions

The top-token plots now have distribution companions:

- `attention_top20_patient_boxplot.png`
- `loo_top20_positive_negative_boxplot.png`
- `ig_top20_positive_negative_boxplot.png`

Each box describes actual scores among patients who have that concept. The box
spans the 25th-75th percentiles, the center line is the median, the whiskers use
1.5 times the IQR, the red diamond is the mean, and **every actual patient is
plotted**, including outliers. Attention occurrences are averaged within each
patient/concept first; LOO and IG already provide one concept effect per patient.
These distribution whiskers are **not confidence intervals**. The separate mean
and 95% confidence-interval figures and CSV fields remain available.

The 2,000 resamples are used only to estimate uncertainty in the **mean**. Each
resample draws the same number of patients as observed, with replacement, and
recomputes the mean. No new patients or model evaluations are created, and
bootstrap draws are never plotted as patient observations. The repetition count
is a configurable precision/cost setting, not a patient count.

`ig_over_ehr_position.png` shows mean signed IG against the absolute EHR token
index. Blue indicates a negative contribution, zero is neutral, and red indicates
a positive contribution. Every patient-position score is overlaid in gray; a band
shows the mean's pointwise 95% bootstrap interval. `ig_by_ehr_position.csv` includes
means, medians, quartiles, patient support and confidence intervals.

Positions are zero-based EHR indices (including CLS), **before** inserting survey
soft tokens. The x-axis covers the retained EHR length. Only MedRep embeddings are
attributed: non-MedRep positions remain unscored gaps, and the line does not bridge
those gaps or pretend their IG is zero. The position analysis uses **all retained
MedRep occurrences**, including concepts outside the top-K feature summary.
Patient support can decrease at later positions; it is saved explicitly. A trend
can reflect concept identity, chronology, patient mix or length, and does not by
itself establish a positional effect.

Equivalent position curves, distribution plots and source data are saved in
every gene's folder. Empty gene groups receive explicit position diagnostics.

### Per-gene results

Attention, LOO and IG run for **every saved model gene**, for both history models
and separately for cancer and non-cancer patients. Attribution computations are
reused rather than rerunning identical model forwards per gene.

These baselines predict a **single binary susceptibility score**. A gene report
therefore explains that binary score **among carriers of that gene**; it is not
an attribution to a gene-specific output head. Gene membership is reconstructed
from the entries table using the saved label-vector order and validated against
the saved binary labels. A multi-gene carrier may appear in multiple reports.

For example, the principal BRCA1 table is:

```text
OUTPUT/full_history/cancer/per_gene/BRCA1/BRCA1_feature_relevance.csv
```

There is an equivalent file under `pre_malignancy/`, and under `non_cancer/`.
Each gene has its own folder containing that combined CSV, carrier membership,
method-specific carrier observations (including occurrence-level IG), attention plots, positive/negative
LOO/IG plots, patient box plots and colored IG position curves. `per_gene/gene_index.csv` lists all genes, carrier counts and paths.
Genes with no sampled carriers still receive a CSV and explicit diagnostic;
undefined plots are omitted. The default 1,000-patient sample can miss rare
carriers: use **`--sample-size 0`** to include all saved holdout patients.

Columns without a group prefix describe gene carriers. `control_*` columns
summarize overall mutation-negative patients in the same cohort/sample;
**other-gene carriers are excluded from controls**. `difference_*` columns give
carrier minus control conditional means and independent-group bootstrap intervals.
The shared controls are documented once in `per_gene/controls/`. Each gene uses
the same top-K cohort candidate universe as the main analyses, allowing consistent
comparisons rather than selecting a different universe for each gene. Counts in
`*_n_patients` are the actual token-present patient support in that subgroup.

Use `--genes BRCA1 BRCA2` to explicitly restrict reports; the default is all genes.
Use `--entries-path /new/entries.csv` if the original label table has moved.

### Confidence intervals and patient-level observations

The main and per-gene attention, LOO and IG summaries include `*_ci95_low`,
`*_ci95_high`, `*_n_patients`, `*_std`, `*_ci_status` and `*_low_support`.
Intervals use **2,000 percentile-bootstrap resamples of patients** by default,
with a reproducible seed. Change this with `--bootstrap-repetitions` (minimum 100).
Repeated attention occurrences are collapsed within patient/concept before
resampling, avoiding an artificial increase in independent sample size.
The same patient-bootstrap approach is used for temporal means and source-group
attention. No extra model training is performed for resampling.

A confidence interval for a mean is different from the spread of individual
patient scores. A normal approximation would use `mean +/- 1.96 * SD / sqrt(n)`,
not `mean +/- 2 * SD`. Bootstrap intervals need not be symmetric and do not assume
that individual attribution values are normally distributed. They still require
representative, independent patients and are uncertain when support is sparse.

CIs are undefined below **two token-present patients**, and support below ten is
flagged. With constant observed values a percentile bootstrap may have zero width;
this describes the observed sample and does not establish certainty. Each CI is
pointwise, conditional on the fitted model, analyzed sample, token presence and
selected feature universe. It does not capture retraining variability, top-token
selection uncertainty, or simultaneous coverage over thousands of tokens.
The interval is around an aggregate mean, not around each deterministic patient's
individual attribution.

Representation-cluster enrichment tables additionally include exact conditional
odds-ratio 95% intervals (`odds_ratio_ci95_low/high`). Their existing Fisher tests
and BH-adjusted p-values are retained. Representation coordinates, cluster labels,
numerical IG completeness errors and rank-agreement diagnostics are descriptive
outputs; they are not assigned artificial patient-mean confidence whiskers.

### Comparing survey, MedRep and ordinary EHR attention

`modality_attention_per_token.png` is the requested three-bar comparison of raw
mean attention per token. Every dot is one patient's within-category average;
each bar is the equal-patient mean, with a 95% bootstrap interval.
`modality_attention_normalized.png` divides by each patient's uniform attention
baseline (1 = uniform); `modality_attention_mass.png` shows total category mass.
This separates token-level preference from the effect of different token counts.

All categories use the **same final pooling layer**. Survey tokens here are the
learned survey **soft tokens inserted into the EHR backbone**, not the original
survey WordPiece tokens. Ordinary EHR tokens include prompt text, demographics,
dates, visit markers and separators. CLS and padding are excluded. Category
counts and masses are saved per patient; masses sum to one within numerical
precision. Patients without MedRep tokens have undefined MedRep per-token means,
and zero MedRep mass, rather than an invented per-token zero.

After contextual encoding, token representations can mix information across
sources. This plot describes attention allocation, not a causal test of MedRep's
predictive utility. The existing LOO and IG tests provide complementary evidence.

### Leave-one-out is a perturbation estimate

The requested “leave-one-out SHAP” calculation is preserved and labeled as a
**conditional leave-one-out effect / SHAP-style perturbation estimate**. It is not
an exact Shapley value or an average over feature coalitions. Redundancy and feature
interactions can make its attribution differ from a coalition-based SHAP method.
Masking preserves positions rather than rebuilding and shifting the sequence.

### IG baseline and convergence

All retained MedRep vectors, including concepts outside the selected top 1,000, are
interpolated from zero together. Non-MedRep text, survey soft-token context, masks,
and positions remain fixed. Attribution is conditional on that context; zero
vectors are a reference embedding, not a realistic patient with no EHR.

`ig_completeness.csv` checks, for every patient:

```text
sum(all MedRep occurrence IG) ≈ full logit − zero-MedRep-reference logit
```

IG is now computed by **Captum `IntegratedGradients`**, using `method="gausslegendre"`, a zero-MedRep baseline, and Captum's convergence delta. Each patient is one Captum input, with all of that patient's clinical occurrences attributed jointly. The default is 64 quadrature steps. Errors are flagged using
`abs(delta) <= ig_atol + ig_rtol * abs(logit_difference)` with defaults 0.001 and
0.05. The diagnostic sum includes **all retained MedRep occurrences**, so the
check remains valid when only the selected top-1,000 concepts appear in the feature
summary. Review flagged patients and increase `--ig-steps` if needed. Signed
attributions are summed, not converted to absolute values before aggregation.

### Clusters and enrichment

By default, `--representation backbone_mean` uses the mean of final non-CLS,
non-padding EHR/fusion outputs, including the survey soft-token outputs. The
runner also saves final `backbone_cls` and the normalized attention-`pooled`
classifier input; choose either with `--representation`.

KMeans defaults to four clusters and reduces the number when the sample has fewer
distinct representations. Cluster membership is determined before 2-D visualization,
in PCA representation space, rather than by visual gaps in a UMAP/t-SNE plot.
Silhouette score, PCA settings, and cluster sizes are saved. Very small or constant
samples receive an explicit diagnostic instead of fabricated cluster structure.
Cluster enrichment uses distinct-patient presence, not repeated event counts.
BH correction covers all cluster–concept tests jointly within that model/cohort.
Plots use a 0.5 continuity correction to make log2 odds ratios finite; Fisher tests
use the original integer counts.

The prediction threshold does not define these clusters or their enriched
concepts. It changes only the descriptive predicted-positive fraction in a
cluster summary, not the new directional consensus.

Feature enrichment, representation proximity, and attention are associations.
Their agreement with perturbation/IG results is useful supporting evidence; these
analyses alone do not establish causal clinical effects or prove that an attention
weight is a feature's causal importance.

## Output layout

Each baseline has separate `cancer/` and `non_cancer/` subfolders. For example:
`OUTPUT/full_history/cancer/`.

| Files in each model/cohort folder | Contents |
| --- | --- |
| `analysis_config.json`, `analyzed_patients.csv` | Parameters, checkpoint provenance, and exact held-out patient IDs |
| `prepared_inputs.jsonl.gz` | Reconstructed model inputs and aligned rendered visit dates |
| `selected_features.csv` | Prevalence ranks, patient/occurrence counts, and OMOP concept annotations |
| `patient_predictions.csv` | Labels, logits, probabilities, and prediction-group membership |
| `patient_representations.npz` | All three 768-D patient representations, with subject IDs |
| `attention_occurrences.parquet` | **Every** retained MedRep attention score, position, and visit date |
| `attention_feature_summary.csv`, `attention_top20_*.png` | Attention means and requested individual-value overlays |
| `loo_patient_tokens.parquet`, `loo_feature_summary.csv`, `loo_top20_positive_negative.png` | All selected patient–concept perturbations and positive/negative means + CI whiskers + all patient points |
| `ig_occurrences.parquet`, `ig_patient_tokens.parquet`, `ig_feature_summary.csv`, `ig_completeness.csv` | Signed IG at both levels, selected-feature summary, and numerical checks |
| `ig_top20_positive_negative.png` | Top positive/negative IG concepts with patient-level effects |
| `consensus/candidate_rankings.csv`, `consensus/ig_loo_*_top50.csv`, `consensus/consensus_*_top50.csv` | All candidate ranks, directional IG/LOO overlaps and final attention-filtered intersections |
| `consensus/consensus_*_top50.png`, `consensus/consensus_metadata.json` | Positive/negative selection-rank heatmaps and exact consensus criteria |
| `representation_clusters.csv`, `representation_metadata.json`, `representation_projection_parameters.npz` | Cluster assignments, both 2-D projections, higher-dimensional projection parameters, and diagnostics |
| `umap_representations.png`, `tsne_representations.png` | Cluster/prediction/label views |
| `latent_cluster_token_enrichment.csv`, `latent_cluster_summary.csv`, `latent_cluster_*_enriched_tokens.png` | Cluster features, prediction/label composition, and enrichment plots |
| `attention_by_calendar_year.csv`, `attention_by_relative_time.csv`, `attention_over_*.png`, `temporal_metadata.json` | Equal-patient-weighted temporal scores, descriptive intervals, and reference definitions |
| `feature_relevance_comparison.csv`, `method_rank_correlations.csv`, `method_rank_agreement.png`, `loo_ig_signed_agreement.json` | Joined results across attention, LOO and IG, rank correlations, and signed-effect agreement |
| `modality_attention_patients.csv`, `modality_attention_summary.csv`, `modality_attention_*.png` | Source-group counts, per-patient values, means, 95% CIs and the three comparison plots |
| `gene_membership.csv`, `per_gene/gene_index.csv`, `per_gene/GENE/GENE_feature_relevance.csv` | Saved-order gene membership and separate per-gene carrier/control/contrast reports, observations and plots |
| `ig_by_ehr_position.csv`, `ig_over_ehr_position.png`, `ig_position_metadata.json` | Signed IG across EHR positions, with patient support, intervals, gaps and color definitions |
| `*_boxplot.png`, `attention_top20_patient_boxplot.png` | Actual patient distributions, with all points and explicit IQR whiskers |
| `plot_data/FIGURE_NAME/` | Exact inputs for each figure: patient points, summaries, box statistics or line segments, plus plotting metadata |
| `analysis_summary.json`, `completed.json` | Coverage, diagnostics, and successful completion marker |

The root contains `baseline_feature_comparison.csv`,
`baseline_prediction_comparison.csv`, `analysis_runs.csv`, `concept_annotations.csv`,
and `run_settings.json`. The comparisons join full and pre-malignancy results by
cohort and MedRep row or patient ID. UMAP coordinates are not directly compared
between independently fitted projections.

## Saved data behind every figure

Every interpretability figure has a matching `plot_data/FIGURE_STEM/` folder
within its model/cohort or gene folder. Depending on the plot, it contains:

- `summary.csv`: the exact selected tokens or position/time/category summaries,
  including plotted means and confidence limits.
- `points.csv.gz` or `observations.csv.gz`: all patient/occurrence observations
  used, with patient IDs and exact jittered plotting coordinates where applicable.
- `box_statistics.csv`: the exact medians, quartiles, IQRs, whisker endpoints,
  outlier counts and patient counts.
- `line_segments.csv`: the exact IG curve segment endpoints and color values.
- `matrix.csv` / `correlations.csv`: exact rank-agreement heatmap data.
- `metadata.json`: score and axis definitions, source categories, color limits,
  plotting seed, gap handling, and filenames. Empty plots save their status too.

`OUTPUT/plot_data_index.csv` maps **every PNG**, including gene figures, to these
data directories. Raw analysis Parquet/CSV/NPZ files are retained as well; data
export is not restricted to the displayed top tokens. Figures can be regenerated
from the saved plotted coordinates, tables and metadata without rerunning IG.
Compressed CSVs are directly readable with `pandas.read_csv`.

The included training runner also saves each table-ablation plot's source metrics,
exact scatter coordinates, marker/color information and axis settings under
`TRAINING_OUTPUT/plots/plot_data/`, with `plots/plot_data_index.csv` as its index.

## Useful commands

Run all analyses on both baselines:

```bash
python run_all_interpretability.py --training-output-dir /your/training_output
```

Use all saved validation patients (potentially expensive):

```bash
python run_all_interpretability.py --training-output-dir /your/training_output --sample-size 0
```

Reuse matching completed model/cohort analyses:

```bash
python run_all_interpretability.py --training-output-dir /your/training_output --resume
```

For a smaller verification run, lower `--sample-size`, `--top-k`, and `--ig-steps`.
These flags change coverage and numerical precision; they are recorded in outputs.
All seven analysis families, including per-gene reports for the three attribution methods, are enabled by default. To explicitly select a subset, use, for
example, `--methods attention temporal`. Other options include `--cohorts`,
`--full-model-dir`, `--pre-model-dir`, `--output-dir`, and `--device`.
`--help` lists every option without loading training dependencies.

Data paths normally come from each model's saved `config.json`. If the data moved,
pass `--meds-database`, `--survey-path`, `--medrep-dir`, `--concept-path`,
`--index-path`, or `--embeddings-path` as needed. These override resource locations,
not the saved model architecture or patient partitions.

`--resume` skips a model/cohort only after all requested outputs were completed and
its code, settings, checkpoint hash, split hash, input-file metadata, and patient IDs
match. The updated default output directory has a new name so earlier analysis outputs remain available. An incomplete job restarts from the beginning. Changed parameters require a
new `--output-dir`; existing results are not silently mixed.

### Runtime

The default is up to 1,000 patients **per evaluation cohort**, two models, 1,000
candidate concepts, and 64-step IG. Leave-one-out runs every selected concept present
in every analyzed patient; it can require many model evaluations. Repeated
perturbations and IG quadrature points are batched using `--loo-batch-size` and
`--ig-batch-size`. Survey context is computed once per patient and reused while
MedRep inputs change. All observation-level values are streamed to compressed Parquet. Gene reports then reuse those saved observations; shared control bootstrap draws are cached once per method/concept rather than recomputed for every gene. They do not add extra transformer forwards.

## Modules

| Module | Responsibility |
| --- | --- |
| `run_all_interpretability.py`, `germline_interpretability/cli.py` | Single entry point and CLI |
| `germline_interpretability/config.py` | Analysis defaults and baseline definitions |
| `germline_interpretability/runner.py` | Resolve models, shared patients, feature sets, all tests, and resume |
| `germline_interpretability/data/` | Saved holdouts, exact inputs, dates, prevalence ranking, concept names |
| `germline_interpretability/model/adapter.py` | Expose final states and differentiable MedRep inputs using saved model layers |
| `germline_interpretability/analyses/` | Attention, LOO, IG, enrichment, representations, temporal analysis, method comparison |
| `germline_interpretability/reporting/` | Publication-style plots and individual observation overlays |
| `germline_interpretability/utils/` | Streaming Parquet, JSON, and provenance |
| `germline_ablation/` | Unchanged shared training/checkpoint/input implementation |
| `tests/` | Method oracles and synthetic checkpoint integration checks |

## Verification

```bash
python -m unittest discover -s tests -t . -v
```

The checkpoint integration tests use synthetic cohorts, small randomly initialized BERT/ModernBERT
checkpoints with 768-dimensional outputs, and actual UMAP/t-SNE. They verify native
forward equivalence, repeated-concept masking, MedRep gradients, IG against an
additive oracle, IG completeness, patient-prevalence ranking, Fisher/BH behavior,
equal-patient temporal weighting, all tests on both models/cohorts, saved holdouts,
output completeness, and skipping matching completed analyses. They require no real
patient data, GPU, or model downloads. Synthetic checks do not establish real-model
feature relevance.

## Method references

- [Percentile bootstrap intervals, SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
- [Exact conditional odds-ratio confidence intervals, SciPy documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.OddsRatioResult.confidence_interval.html).
- [Integrated gradients and completeness, Captum documentation](https://captum.ai/api/integrated_gradients.html), based on [Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365).
- [SHAP's coalition-based attribution definition](https://shap.readthedocs.io/en/latest/).
- [UMAP's clustering guidance and projection caveats](https://umap-learn.readthedocs.io/en/latest/clustering.html).

The numerical/reporting checks can also run independently:

```bash
python -m unittest tests.test_uncertainty tests.test_position_reporting -v
```

See `VALIDATION.md` for the checks actually executed for this update and the limits
of the available verification environment.

### Device selection

Both runners accept `--device auto`, `--device cuda`, `--device cuda:0` (or another visible GPU index), and `--device cpu`. Automatic/index-free CUDA selections are resolved to the current visible GPU's explicit index before activation.

### External Parquet dates

If an external Parquet file contains unavailable BigQuery `dbdate` or `dbtime`
pandas dtype metadata, the shared reader retries using Arrow's physical values
without restoring that pandas metadata. Cancer dates are still parsed and
validated before training; source files are not rewritten. Other read errors
remain visible. No additional `db-dtypes` dependency is required.

### Training shared-memory allocation failures

For `RuntimeError: unable to allocate shared memory(shm)` in DataLoader workers,
stop the failed/stalled run with Ctrl+C and use the recovery entry point:

```bash
python run_all_models_no_workers.py --resume --device cuda:0 --output-dir /your/existing/output
```

Place this file beside the existing `run_all_models.py`. Keep the original
training flags and data paths. The launcher forces zero DataLoader workers for
both training and evaluation, avoiding multiprocessing tensor transfers, and
sets `TOKENIZERS_PARALLELISM=false`. Cached tokens and matching completed models
are reused. The interrupted model restarts from its beginning; optimizer state
is not restored. Data loading may be slower.

The saved requested settings remain intact for compatibility; actual loader
settings are recorded in each newly run model's `data_loader_runtime.json`.
The launcher does not disable the existing configuration/source/input checks.
Adding only this launcher leaves the training source fingerprint unchanged.
Do not add `--workers 0` when resuming a run whose saved setting is 2: that changes
its requested configuration and fails the existing compatibility check. For a
fresh output folder, ordinary `run_all_models.py --workers 0` is also supported.
