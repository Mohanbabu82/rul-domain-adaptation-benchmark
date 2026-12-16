# Sensor compatibility and feature mapping

## Feature spaces

| Asset | Inputs used by v2 | Removed from inputs | Time axis | Unit of independence |
|---|---|---|---|---|
| C-MAPSS FD001 / FD003 | 3 operating settings + 21 sensors. Columns with zero variance in the **training** engines are dropped automatically (executed runs dropped os3, s1, s5, s10, s16, s18, s19) | — | cycle | engine |
| IMS bearings | 9 statistics of one accelerometer channel per bearing: mean, std, RMS, peak, kurtosis, skewness, crest factor, dominant frequency, spectral energy. Test 1 uses channels 1, 3, 5, 7 (x-axis); tests 2 and 3 use channels 1–4 | the second test-1 channel (6, 8, …) so that all bearings share 9 features | file timestamp (10-min snapshots; 5-min at the start of test 1) | bearing (failed: T1-B3, T1-B4, T2-B1, T3-B3) |
| Naval propulsion | 16 variables: lever position, ship speed, GT shaft torque, GT rpm, GG rpm, both propeller torques, HP turbine exit T and P, compressor inlet/outlet T and P, exhaust P, turbine injection control, fuel flow (compressor inlet T and P are constant and dropped on training data) | **kMc, kMt** (targets) and the original engineered `1−kMc`, `1−kMt` | none (steady-state grid) | kMc level |

## Can sensors be equated across assets?

| Pair | Physically related variables | Equivalent? | v2 decision |
|---|---|---|---|
| C-MAPSS ↔ IMS | none. Thermodynamic gas-path sensors vs bearing vibration | No | Per-asset adapters (`encoding: adapters`). The original union + median fill is run only as a negative control |
| C-MAPSS ↔ naval | Compressor outlet temperature (C-MAPSS T30 HPC outlet vs naval T2); compressor outlet pressure (P30 vs P2); core / gas-generator speed (Nc vs GG rpm); shaft speed (Nf vs GT rpm, a different spool); fuel flow (C-MAPSS gives only the ratio phi = fuel flow / Ps30) | Partial, different engines and units | Not used for joint training in v2 (S2 is listed as future work). Naval runs alone as condition estimation |
| IMS ↔ naval | none | No | not combined |

## Why zero or median imputation is not a mapping

Filling a foreign column with a constant gives every sample of an asset the same value in that column. The model can then identify the asset from the input alone. The original pipeline's domain probe reached 0.9995, and the constant-column audit found C-MAPSS 96/96, naval 93/93 and IMS 41/41 constant foreign columns. A constant fill implies nothing about what a sensor of one machine means for another.

With adapters, padding slots are filled with exact zeros. Each slot only reaches its own asset's adapter weights, so no value is shared between assets. Each asset is also standardised with its own training statistics.
