"""Replay the archived blind validation with the installed pruning module.

Usage: python validate_pruning_replay.py v040_R6_VALID_summary.zip
No reference moment tensors, waveform downloads or inversions are required.
"""
import argparse
import zipfile

import numpy as np
import pandas as pd
from BayesISOLA import cmt_prune as pruning


def validate(archive):
    """Recompute the shortlist, network checks, acceptance and final choice."""
    limits = pruning._Limits(0.70, 5, 5, 2)
    trial_count = 0
    with zipfile.ZipFile(archive) as z:
        summary = pd.read_csv(z.open("v040_R6_VALID_summary.csv"))
        for _, event in summary.iterrows():
            evid = str(event.evid)
            prefix = f"{evid}/v040_R6_VALID/"

            def read(filename, directory=".", **kwargs):
                path = prefix + ("" if directory == "." else directory + "/") + filename
                return pd.read_csv(z.open(path), **kwargs)

            def components(directory="."):
                return read("results/station_df.csv", directory,
                            dtype={"network": str, "station": str, "location": str})

            baseline = read("results/solution_summary.csv").iloc[0]
            support = read("results/jackknife_summary.csv").iloc[0]
            edge = read("results/grid_edge_diagnostic.csv").iloc[0]
            candidates = read("results/jackknife_combinations.csv")
            conditional = (read("results/conditional_jackknife_summary.csv").iloc[0]
                           if support.conditional_status == "evaluated" else None)
            shortlist, reason = pruning.choose_candidates(
                baseline, support, candidates, limits,
                conditional_summary=conditional, baseline_edge=edge)
            expected = event.shortlisted_candidates
            expected = "" if pd.isna(expected) else expected
            assert ",".join(str(c.candidate_id) for c, _, _ in shortlist) == expected, evid
            assert reason == event.selection_reason, evid

            selected = "."
            trials = read("pruning_trials.csv")
            assert len(trials) == int(event.n_trials), evid
            for _, trial in trials.iterrows():
                directory = trial.trial_directory
                candidate = candidates.loc[candidates.candidate_id.eq(trial.candidate_id)].iloc[0]
                checks = pruning.compare_processing(
                    read("metadata/station_selection.csv"),
                    read("metadata/station_selection.csv", directory),
                    candidate, limits, original_components=components(),
                    actual_components=components(directory))
                heldout = pruning.heldout_comparison(
                    read("results/station_jackknife.csv"),
                    read("results/station_jackknife.csv", directory),
                    checks, limits, float(support.min_valid_frac))
                assessment = pruning.assess_trial(
                    baseline, support, edge, read("results/solution_summary.csv", directory).iloc[0],
                    read("results/jackknife_summary.csv", directory).iloc[0],
                    read("results/grid_edge_diagnostic.csv", directory).iloc[0],
                    candidate, limits, checks=checks, heldout=heldout)
                for key, value in {**checks, **heldout, **assessment}.items():
                    actual = trial[key]
                    if isinstance(value, (float, np.floating)):
                        # Eigensystem angles near zero have microdegree roundoff.
                        same = np.isclose(value, actual, atol=5e-6, rtol=1e-8, equal_nan=True)
                    else:
                        same = (value == actual or (isinstance(value, str)
                                                    and value == "" and pd.isna(actual)))
                    assert same, (evid, directory, key, value, actual)
                trial_count += 1
                if assessment["adopt"]:
                    selected = directory
            assert selected == event.selected_directory, evid
            assert np.isclose(read("results/solution_summary.csv", selected)
                              .variance_reduction.iloc[0], event.selected_VR), evid
        print(f"PASS: {len(summary)} shortlists, {trial_count} full-trial assessments, "
              f"{len(summary)} final selections.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Blind validation ZIP with the exported CSVs.")
    validate(parser.parse_args().archive)
