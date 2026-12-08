# Apply the 0.4.0 replacement overlay

This archive contains only new or changed paths relative to the supplied `BayesISOLA_v040.zip` checkout. Extract into the repository root (the directory containing `pyproject.toml`), not into the installed package directory. Preserve the repository's existing Fortran sources, CI configuration, example data, licences and unchanged resources.

1. Commit or back up local changes before overlaying the files.
2. Inspect `git status` and `git diff` after extraction. Do not reapply older collective, frequency or pruning overlays afterward.
3. Follow `VALIDATION.md` to build and test the installed release wheel before tagging or uploading. The scientific policy is frozen; the full wheel gate is still pending.

`readme_figures/cover.png` preserves the original example. The new workflow and pruning figures can be regenerated using `python readme_figures/generate_figures.py` from the source checkout. The latter reads the compact numerical regression fixture.
