# Verification of interpretability and directional consensus

## Training schedule and order

The standard, module, and zero-worker entry points list all 18 existing
configurations with the two baselines first, then the two survey-only runs.
The other configurations retain their previous order. Checks verified the
default 5 frozen and 10 fine-tuning epochs, explicit CLI epoch overrides, and
the actual optimizer group rates with PyTorch constructors stubbed. The
regression suite below passed again (42 passed, 3 skipped); Python syntax
checks passed. GPU training was not run.

## Directional consensus release

The selected CPU/reporting regression suite completed with **42 passed and
3 skipped**:

```bash
python -m unittest tests.test_consensus tests.test_uncertainty \
  tests.test_position_reporting tests.test_device tests.test_parquet_compat \
  tests.test_safe_loader_launcher tests.test_interpretability_recovery -v
```

Ten new checks verify exact two-stage intersections, independent positive and
negative top-50 cutoffs, signed means rather than absolute means, a shared
attention filter, deterministic ties, missing/zero/nonfinite estimates, no
artificial results for empty intersections, and retained support/CI fields.
They also verify the three-method rank heatmap and rejection of the removed
prediction-enrichment method. The real `run_group` orchestration is exercised
with attribution/model stubs and real consensus/comparison reporting.

The complete reports-only workflow ran from synthetic CSV summaries for both
history periods, both cohorts and a gene in each group, producing actual PNGs,
CSV lists, source-data exports, catalogues and input hashes. Input bytes remained
unchanged. Missing groups and missing gene summaries are explicitly reported;
overwriting a nonempty output or writing inside the input tree is rejected.
Positive, negative and empty-intersection plots were visually inspected.

Every Python source passed syntax checks. In that release all **39 training
package/entry-point files** matched the prior archive byte for byte.
Interpretability source and settings signatures changed in that release; old runs should use
`run_saved_interpretability_reports.py` to obtain the new reports. Empty-summary
numeric fixes are now included in the standard reporting code.

PyTorch, Captum, Transformers, MEDS Reader, PyArrow and UMAP are unavailable in
this verification environment. The three skips concern real PyArrow and
PyTorch I/O checks; real transformer inference, Captum integration and the
GPU/checkpoint pipeline were not run. The included full pipeline test was
updated to expect consensus outputs instead of prediction enrichment, and can
be run in the training environment with the full dependency set.

## Earlier release verification

The sections below record checks from earlier updates; their statements about
an unchanged interpretation signature apply to those earlier releases only.

Executed for this update:

- **14 numerical/reporting/input-format tests passed** with:

  ```bash
  python -m unittest tests.test_uncertainty tests.test_position_reporting -v
  ```

  These check patient weighting and confidence intervals; missing/single-patient/constant support; gene membership and mutation-negative controls; source attention mass; the demographics-first EHR format; position means and support; missing position gaps; no artificial zero attributions; exact line endpoints/colors; one real point per token-present patient in box plots; saved quantiles/whiskers; and source-data coverage for every interpretability and training scatter-plot family. Gene-level catalogue coverage is tested too.
- The updated top-20 attention / top-20 positive-and-negative overlay oracle passed: original and distribution views retain every observation for the displayed concepts.
- CLI help ran without site packages. The included training entry point listed all 18 experiments without training dependencies.
- All Python files compiled successfully.
- Synthetic position curves and patient box plots were generated and visually inspected. The example values are synthetic, not model findings.

The gene-report tests replace Parquet I/O with pickle only inside a test mock scope because PyArrow is unavailable. This replacement is never used in production. The source-attention partition test uses array wrappers in place of model tensors. The training scatter export test supplies synthetic metrics and a fixed signature, exercising real plotting/data export without model inference.

This environment lacks PyTorch, Captum, Transformers, MEDS Reader, PyArrow and UMAP; dependency installation was blocked by network policy earlier in the session. Therefore **actual Captum gradients and transformer inference were not executed for this update**. The full suite includes additive and nonlinear IG oracles, batching-invariance and completeness tests that now exercise Captum, plus the complete two-model/four-cohort-job checkpoint pipeline. Run it in the training environment after installing requirements:

```bash
python -m unittest discover -s tests -t . -v
```

No real patient data or trained production checkpoints were available. Numerical/reporting checks do not establish biological feature relevance.

## CUDA device-selection fix

Four regression checks passed with `python -m unittest tests.test_device -v`: automatic CUDA selection, index-free `cuda`, explicit `cuda:N` indices, and CPU fallback. Both runners share the resolver, which converts index-free CUDA selections to the current visible GPU index and passes an integer to `set_device`. These tests emulate the CUDA API; physical GPU execution was unavailable. Both entry-point help/list commands and compilation also passed.

## External Parquet metadata compatibility

`python -m unittest tests.test_parquet_compat tests.test_device -v` completed with
**7 passed and 1 skipped**. Three new checks verify normal reads, the targeted
`dbdate`/`dbtime` fallback with date/null/column preservation, and propagation of
unrelated errors. The fallback's Arrow API is mocked in these checks. A fourth
test writes a real Arrow date file with `dbdate` metadata and verifies unchanged
source bytes; it is included but skipped here because PyArrow is unavailable.
Both code packages compiled successfully. Real input Parquet and GPU training
remain unverified in this environment.

## Shared-memory recovery entry point

`python -m unittest tests.test_safe_loader_launcher -v` completed with **3 passed
and 1 skipped**. The checks exercise the launcher with mocked training modules:
both train/evaluation loaders receive effective `workers=0`; original requested
settings and run signatures remain unchanged; the runtime override is saved;
exceptions propagate; function bindings/environment restore after failure.
Help and all 18 experiment listings run without model dependencies. The real
PyTorch DataLoader smoke test is included but skipped because PyTorch is absent.
The launcher/tests compile. A before/after checksum confirms that the complete
training-package/standard-entry-point fingerprint is unchanged by this update.
No GPU training or actual worker/shared-memory failure was reproduced here.

## Empty gene concepts and attribution recovery

`python -m unittest tests.test_interpretability_recovery -v` completed with
**8 passed and 1 skipped**. The new checks cover an actual per-gene reporting
call where a carrier has no selected candidate concepts, all-missing numeric
means and intervals, ranking object-backed numeric scores, status plots without
invented zero effects, and preservation of IG positional data outside top-K.
They exercise complete saved forward/attention, LOO and IG reuse without calling
the supplied model function, reject truncated or mismatched patient coverage
and non-finite observations, and require recomputation of incomplete IG output.
The runtime context restores function bindings after failure. CLI help works
without model dependencies, and the original complete interpretation source
signature remains unchanged:
`7a0acff295cd40766f2cb4622e00fb881462137cea37be558613be5edee26813`.

The Parquet footer/batch reader is emulated in the recovery tests; a real Arrow
round-trip check is included but skipped here because PyArrow is unavailable.
The gene report check mocks only Parquet I/O using pickle within its test scope.
All plots and numerical summaries in that check use the real reporting code.
GPU inference and a real patient recovery were not available in this environment.

The existing uncertainty, position-reporting, device, Parquet-compatibility and
safe-loader regression checks also completed: **24 passed and 2 skipped**.
All Python source passed syntax checks. Production package files and the
standard entry point were deliberately not edited: the new recovery launcher
applies its fixes in memory so existing resume compatibility checks remain valid.
