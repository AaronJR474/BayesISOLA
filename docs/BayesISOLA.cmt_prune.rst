BayesISOLA.cmt_prune
====================

Optional downstream station-network selection
----------------------------------------------

``auto_prune`` operates on a successfully completed, unpruned baseline with
collective jackknife CSV exports. It is independent of any external moment
tensor catalogue and is never invoked automatically by ``run_auto_cmt``.

Use the original positional event arguments and keyword options::

   from BayesISOLA.workflows import run_auto_cmt
   from BayesISOLA.cmt_prune import auto_prune

   run = run_auto_cmt(*args, **options)
   decision, trials, trial_work = auto_prune(args, options, vr_target=0.70)

Keep the original waveform inventory, baseline exports and any shared GF store
until the call completes. The return values and audit CSVs describe a provisional
network preference. Boundary flags, ambiguous sources and unavailable held-out
comparisons are reported independently of the preference. The user may also
inspect the existing jackknife tables and execute manual before/after drops.

The policy evaluates at most two distinct computed candidates, both relative to
the original baseline, and stops at the first acceptable full inversion. It
requires network and processing consistency and compact mechanism consensus.
Changed sources are vetoed if both comparable held-out error summaries worsen.
The held-out comparisons are diagnostics on independently optimized windows
and whitening estimates, not a paired likelihood test. No threshold is a
calibrated measure of absolute source accuracy.

API reference
-------------

.. automodule:: BayesISOLA.cmt_prune
   :members: auto_prune
