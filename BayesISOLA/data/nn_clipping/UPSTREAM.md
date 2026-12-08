# USGS gmprocess ClipNet model provenance

The files `masterF.txt`, `weight_1.csv`, `bias_1.csv`, `weight_output.csv`
and `bias_output.csv` are copied **unaltered** from the `nn_clipping`
model supplied with the user's archived `groundmotion-processing-main` source:

`src/gmprocess/data/nn_clipping/`

The clipping-feature and neural-inference implementation in
`BayesISOLA/waveform_qc.py` is adapted from:

- `src/gmprocess/waveform_processing/clipping/clipping_check.py`
- `src/gmprocess/waveform_processing/clipping/clipping_ann.py`
- `src/gmprocess/waveform_processing/clipping/clip_detection.py`
- `src/gmprocess/waveform_processing/clipping/max_amp.py`
- `src/gmprocess/waveform_processing/clipping/histogram.py`
- `src/gmprocess/waveform_processing/clipping/ping.py`

**Attribution / bibliography**

Kleckner, J. K., Withers, K., Thompson, E. M., Rekoske, J. M., Wolin, E.,
and Moschetti, M. P. (2022). Automated Detection of Clipping in Broadband
Earthquake Records. *Seismological Research Letters*, 93(2A), 880–896.
https://doi.org/10.1785/0220210028

The upstream neural-network *code framework* acknowledges Bellagamba,
Lee, and Bradley (2019), *A Neural Network for Automated Quality Screening
of Ground Motion Records from Small Magnitude Earthquakes*, *Earthquake
Spectra*, 35(4), 1637–1661, https://doi.org/10.1193/122118EQS292M.
That paper is **not** the source of the clipping model weights.

Upstream source: https://code.usgs.gov/ghsc/esi/groundmotion-processing
Upstream software license: `LICENSE.md` in that repository (USGS public domain;
CC0 1.0 Universal worldwide). The original files were supplied by the user;
no version/commit hash was available in the ZIP and none is asserted here.
No USGS endorsement is implied.

**Port-specific differences**

- Replaces the `gmprocess.StationStream` API with a non-mutating function
  accepting a raw-count ObsPy Stream, Trace, or Trace-like sequence.
- Reads the original weight CSV files directly using NumPy.
- Replaces `statsmodels.tsa.holtwinters.ExponentialSmoothing` for the fixed
  alpha histogram smoothing with an analytic least-squares initialization.
- Preserves the original five input features, scaling, network weights,
  0.2 decision threshold, and preprocessing constants. (The smoothing
  initialization may differ at floating-point precision in edge cases.)
- Returns a structured result rather than setting `gmprocess` fail flags.
- Does not run MouseTrap or apply other waveform QC implicitly.

**Scientific limitation:** the model was developed for broadband earthquake
records. Current USGS gmprocess also applies the clipping check to strong-
motion instruments; the BayesISOLA port follows that upstream behaviour.
Independent validation remains advisable for HN/BN/EN responses and for
stations outside the model's magnitude/distance range. All input waveforms
must be original raw counts, never response-corrected physical units.
