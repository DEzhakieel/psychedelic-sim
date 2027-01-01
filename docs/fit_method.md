# Fitting the simulator to EEG effect sizes

This document describes the empirical fit behind `--fit`. The fit is a
**regularised correspondence fit** between scale-free EEG features and the
same features computed from the simulator's eight processes. It is not a
biophysical inversion, not a neural-network training procedure, and not a
claim that the ten control axes are measured quantities.

The pipeline has two independent halves:

1. `scripts/fetch_features.py` streams public EEG recordings, computes a
   compact feature table, and discards the raw data.
2. `psychedelic-sim --fit --fit-input features/features.csv` standardises the
   drug-versus-placebo effects, runs the simulator at candidate control
   vectors, and writes `outputs/fit/fit.json` plus `outputs/fit/fit.png`.

No external API is used at inference or fit time. The only numerical
optimiser is `scipy.optimize.minimize(method="Powell")`.

## Datasets

| Dataset | Source | Conditions | N | Channels | Sampling | Window |
|---|---|---|---|---|---|---|
| PsiConnect | NEMAR `on006110` | `ses-01` placebo, `ses-02` 19 mg psilocybin | 65 | 64 | 500 Hz → 250 Hz | longest marked resting block, trimmed to ≤260 s |
| Inhaled DMT | NEMAR `nm001094` | `task-ec` baseline, `task-dmt` acute | 35 | 24 | 500 Hz → 250 Hz | 60–540 s |
| Ayahuasca | Harvard Dataverse `doi:10.7910/DVN/VVE6QC` | T0 baseline; mean of 50, 75, 100, 125 min | 16 | 63 | processed PSD, 1–30 Hz | ten-minute windows |

The ayahuasca deposit contains only FieldTrip spectra (`data_all_mean`,
log10 power, shape subject × time × channel × frequency). Time-domain features
(LZ complexity and coherence) therefore cannot be computed for that dataset,
and its coupling axis `C` stays at the literature prior.

LSD and mescaline remain unfitted. No public raw EEG dataset with the required
paired design was identified for them; the corresponding profiles stay at
their literature priors.

## Features

Both modalities are reduced to the same scale-free descriptors:

| Feature | Definition | Free axis |
|---|---|---|
| `spectral_entropy` | normalised Shannon entropy of the mean power spectrum | `S` (−) |
| `spectral_flatness` | geometric/arithmetic mean ratio of the spectrum | `N` (+) |
| `aperiodic_exponent` | positive log-log spectral slope over 1–45 Hz | `P` (+) |
| `lz_complexity` | normalised LZ76 complexity of the median-binarised signal | `S` (−) |
| `global_coherence` | mean imaginary coherence across channel pairs | `C` (+) |
| `within_between_ratio` | within-region / between-region imaginary coherence | `C` (−) |
| `relative_low_power` | fraction of power below half the median frequency | `A` (−) |
| `relative_high_power` | fraction of power above 1.5× the median frequency | `E` (+) |
| `lag1_autocorrelation` | mean lag-one autocorrelation | diagnostic only |

A positive sign means the feature is expected to rise with the axis. `S` is
self-model *stability*, so higher entropy and complexity indicate a lower `S`.

The axes `G`, `M`, `R` and `T` have no documented feature mapping and are held
at their literature prior. `R` is excluded even though it has an intuitive
interpretation, because the EEG features do not identify it independently of
the other axes.

### EEG preprocessing

- PsiConnect's first block is not always resting state: block order varies
  across participants and sessions, and some recordings begin with video.
  The fetcher reads the BIDS event table, pairs adjacent `Resting_state`
  start/end markers, keeps the longest uninterrupted block, trims 20 s from
  each edge (10% for short blocks), and caps the window at 260 s. Sessions
  with an interrupted or unpaired resting block are skipped.
- BrainVision and BDF recordings are read with MNE, restricted to EEG
  channels, resampled to 250 Hz, and band-pass filtered at 1–45 Hz.
- Channels with a standard deviation below 0.1× or above 10× the median are
  dropped before feature extraction.
- Imaginary coherence is computed on at most 32 evenly spaced channels so the
  pairwise matrices stay tractable and cover the whole scalp.
- LZ complexity uses a contiguous central window of 2000 samples, matching the
  simulator's sampling window. All other features use the full analysis window.
- Scalp channels are mapped to coarse regions (frontal, central, temporal,
  parietal, occipital) from their 10–20 names.

## Empirical effect sizes

For each drug and feature, subjects with both a placebo and a drug recording
are paired. The subject delta is

\[
\Delta_{j,f} = f_{j,\text{drug}} - f_{j,\text{placebo}}.
\]

The group effect is standardised by the between-subject variability of the
placebo condition:

\[
e_f = \frac{\overline{\Delta_f}}
{\max\left(\operatorname{sd}(f_{\text{placebo}}),\ 0.02\,|\bar f_{\text{placebo}}|,\ 10^{-3}\right)}.
\]

The floor prevents a nearly constant placebo feature from producing enormous
z scores. The empirical effect vector is the set of \(e_f\) for the features
that are present.

## Simulator side

The placebo state is the neutral control vector with `N = 0.15`. Its feature
centre \(b_f\) is the mean over `--fit-n-baseline` independent simulations.

The response scale \(s_f\) is the standard deviation of the same feature over
a deterministic design of control vectors. In each draw the six mapped axes
`P`, `E`, `C`, `A`, `S`, `N` are sampled uniformly from 0.15–0.85; the other
axes stay at the placebo values. This scale measures how far a feature moves
across the part of control space that drug profiles occupy. It is deliberately
not the tiny stochastic spread of the placebo state, which would make any
parameter change look infinitely significant.

For a candidate vector \(\theta\),

\[
z_f(\theta) = \frac{\bar f_f(\theta) - b_f}{s_f},
\]

where \(\bar f_f(\theta)\) is the mean over `--fit-n-candidate` simulations.

## Objective

Empirical and simulated z scores have different units (between-subject EEG
standard deviations versus model-design standard deviations), so their
relative scale is not identified. The fit therefore compares the *shape* of
the effect pattern. For the fitted features, the weighted signed correlation is

\[
\rho(\theta) =
\frac{\sum_f w_f\, z_f(\theta)\, e_f}
{\sqrt{\left(\sum_f w_f\, z_f(\theta)^2\right)
\left(\sum_f w_f\, e_f^2\right)}},
\]

and Powell minimises

\[
J(\theta) = \left(\sum_f w_f e_f^2\right)\left(1 - \rho(\theta)\right)
+ \lambda \sum_{a \in \text{free}} \left(\theta_a - \theta_a^{\text{prior}}\right)^2,
\]

with feature weights \(w_f\) (1.0 for the spectral shape features, 0.8 for
LZ, 0.5 for flatness and within/between coherence) and \(\lambda = 0.02\).
Autocorrelation has weight zero because it is nearly saturated in the
simulator's smooth trajectories.

The signed correlation is used instead of the gain-optimised squared error
directly. The latter is flat whenever the simulated pattern is uncorrelated or
anti-correlated with the data: the optimal non-negative gain is then zero, and
Powell has no gradient to leave the literature prior. The signed correlation
penalises anti-correlation and gives the search a direction. It also matches
the hypothesis behind the feature mapping: a drug effect that runs opposite to
the predicted direction is a poor correspondence, not a good fit with a
negative gain.

After the search, a single non-negative least-squares gain is computed at the
fitted vector:

\[
g = \max\left(0,\
\frac{\sum_f w_f\, z_f\, e_f}{\sum_f w_f\, z_f^2}\right).
\]

The reported \(R^2\) is the weighted fit quality of the scaled simulated
pattern:

\[
R^2 = 1 - \frac{\sum_f w_f (g z_f - e_f)^2}{\sum_f w_f e_f^2}.
\]

For \(g>0\) this equals \(\rho^2\). Because \(g\) is constrained to be
non-negative, \(R^2\) is floored at zero: a value near zero with a negative
\(\rho\) means the fitted pattern is anti-correlated with the data, not that a
negative gain improved the fit. Both \(\rho\) and \(R^2\) are reported.

The fit runs Powell's method from three starts: the literature prior and two
±0.12 offsets, clipped to `[0, 1]`. Simulations are deterministic at fixed
seeds, so repeated evaluations are cached. The search is seeded by `--seed`
(default 42). The best objective across the three starts is retained. An axis
reported at 0 or 1 is at the boundary of the model's control cube; the fit is
not extrapolated beyond it.

### Identifiability

After the fit, each free axis is perturbed by ±0.1 and the objective is
re-evaluated. The reported identifiability is the larger objective increase.
Axes with a change below 0.01 are listed as weakly identified. This is a local
sensitivity check, not a confidence interval.

### Current committed result

`features/features.csv` currently contains the 16-subject ayahuasca reduction,
and `outputs/fit/` holds its default-settings fit: \(\rho = 0.94\),
\(R^2 = 0.88\), gain 0.95. The fitted vector is
`P=1.00 E=0.58 A=0.61 N=0.11`, with `E`, `A` and `N` moving away from the
literature prior and `S` staying within 0.01 of it. `P` is at the upper edge of
the control cube, so its value should be read as "as high as the model allows",
not as a precise estimate. `S` is the only weakly identified axis. Ayahuasca is
the only dataset that can be reduced without MNE; the NEMAR extraction adds
PsiConnect and DMT and replaces this artifact with the three-drug fit.

## Output

`outputs/fit/fit.json` contains:

- the input path and full fit configuration;
- the prior and fitted ten-axis vectors;
- the axes constrained by EEG and the axes held fixed;
- empirical and simulated z scores, the gain, correlation \(\rho\), \(R^2\),
  and the objective;
- per-feature diagnostic means and standard deviations;
- the local identifiability scores.

`outputs/fit/fit.png` has one two-panel row per drug: the left panel compares
the empirical and scaled simulated effect patterns, and the right panel shows
the prior-to-fitted control vector, distinguishing EEG-constrained axes from
axes fixed at the prior.

## Reproduce

```bash
# One-time install (MNE is only needed for the NEMAR datasets).
python -m pip install -e ".[eeg]"

# Stream features; resumable, raw recordings are deleted after each subject.
python scripts/fetch_features.py --dataset all --output features/features.csv

# Fit and report.
psychedelic-sim --fit --fit-input features/features.csv --fit-out outputs/fit
```

On a 2-OCPU Always Free VM the feature extraction takes roughly 30–60 minutes
for PsiConnect and 5–10 minutes for DMT; peak disk use is one recording
(~90 MB) plus the output CSV. A three-drug fit at the default settings takes
roughly one to two hours, so run it under `tmux`. The fit is CPU-bound and
deterministic; it does not need a GPU.

## Caveats

- The simulator's time unit is not seconds and its eight processes are not
  electrodes. Only dimensionless, scale-free features are compared.
- The feature-to-axis signs are a documented hypothesis. The sensitivity
  analysis in the output shows which axes the data actually constrain.
- Absolute frequency bands, amplitudes, and channel locations are not
  identified. The fit constrains the *pattern* of drug effects across
  features, not a spectral or spatial forward model.
- Ayahuasca contributes no coherence or LZ features, so its `C`, `G`, `M`, `R`
  and `T` axes remain at the prior.
- The fit is a correspondence analysis. It does not establish a mechanism,
  a receptor action, or a clinical effect.
