# BayesISOLA 0.4.0 release validation

Status: reconciled replacement patch; **native wheel release gate pending**.

## Completed checks

The supplied checkout was reconciled with the collective-jackknife patch, the later source-reviewed patch, and the final blind-tested pruning overlay, in that order. The final pruning module is byte-identical to the final overlay and executable-AST-identical (excluding docstrings) to the blind validation implementation. No scientific acceptance criteria were changed in this reconciliation.

| Check | Result |
| --- | --- |
| Python compilation | Passed |
| Focused QC, frequency, collective/conditional LOO and numerical-array regressions | 96 passed |
| Legacy station controls, native-array orchestration and robustness regressions, using import-only dependency placeholders where necessary | 29 passed |
| Archived blind candidate/acceptance replay | 20 shortlists, 16 full-trial assessments, 20 final selections reproduced |
| New pruning regression tests | 2 passed, including complete 20-event simulated orchestration |
| Archived Linux Axitra binary numerical smoke | 10,368 GF values, exact match to bundled reference (scaled maximum error and NRMSE zero) |

The focused and legacy counts are separate invocations, not a claim of a fully executed dependency-backed suite. The archived-binary smoke used binaries from a previously installed package and a temporary system Fortran runtime compatibility symlink; it does not qualify newly built binaries. No such binaries or symlinks are distributed in this patch. The new pruning fixture contains only numerical exports and sanitized station metadata; no external reference tensors, waveform files or absolute acquisition paths are required. Its replay is based on the completed 20-event blind experiment. The orchestration test replaces native trial calls with those archived exports and checks the actual before/after arguments, shared GF store, decision, and preservation of the baseline.

The initial broad test attempt (excluding five collection-error files) produced 119 passes, 11 failures and one skip. Nine failures were due to unavailable ObsPy, one to missing Fortran sources and one to a broken legacy test reference. The broken test and stale expectations for station-jackknife defaults and centroid metadata were corrected and the affected legacy suite replayed. The retry regression expectations were also updated for deterministic exponential backoff; the real ObsPy-backed retry tests remain to be run.

## Remaining release blockers

The supplied source ZIP omits `fortran/axitra/` and the CI configuration. The test environment lacks ObsPy, scikit-build-core, build and twine; attempted dependency installation was unsuccessful. Consequently the complete native dependency-backed test suite, new Fortran compilation, wheel/sdist creation, installed-wheel checks and new local waveform inversion cannot be marked as passed. Do not publish a release solely on the basis of the offline replay. Retain the complete repository's existing Fortran and CI files when applying the patch.

## Required pre-release checks

Apply the replacement overlay to the complete repository checkout and inspect `git diff`. Use a clean build environment with a working GNU Fortran compiler and the existing platform build/repair configuration. From the checkout:

```bash
python -m pip install --upgrade build twine
python -m build
python -m twine check dist/*
```

Use the repaired distributable wheel from the existing platform build workflow, not an unrepaired Linux development wheel for publication. Install that wheel into a **separate clean environment**, with pytest installed:

```bash
python -m pip install /absolute/path/to/bayesisola-0.4.0-<platform>.whl
python -m pip install pytest
python -m pip check
python /absolute/path/to/checkout/tests/validate_release.py --output /absolute/path/to/new-release-validation-directory
```

Replace placeholders with actual paths. The gate verifies the installed version and executable availability, runs the complete test suite from outside the source checkout (and rejects skips), then performs a local native CMT smoke on the bundled waveform/response example with a small centroid grid and optional pruning. It requires no FDSN requests. It preserves the baseline and checks audit exports. A high-VR or otherwise satisfactory baseline may correctly require no native trial; the archive replay covers both omission and substitution branches and the two-trial stopping path. This gate script has been syntax-checked but its native execution remains pending in the complete installed-wheel environment.

Run the gate for the intended Windows and Linux wheel targets and supported Python versions in the release matrix. Also run a real FDSN acquisition example (network availability permitting) and inspect native plots, HTML outputs and the optional pruning diagnostics. Verify installed resources and ClipNet coefficients. Only after these checks pass should the release be tagged and published. The 200+ event catalogue experiment remains a separate scientific validation, not a substitute for packaging tests.

## Scientific validation and interpretation

The independent blind 20-event experiment reproduced all final selections without using external CMTs. Mean VR increased from 47.21% to 54.07%; median external Kagan discrepancy changed from 20.52° to 22.51°. This supports optional network review, not a claim that pruning universally improves mechanism accuracy. Preserve both baseline and preferred solutions; report boundary limitations and unavailable predictive comparisons. The development-set results and independent validation must remain distinguishable.
