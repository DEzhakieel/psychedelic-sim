# Artificial Psychedelic State — Dynamical Systems Experiment

A small continuous-time dynamical system used as an abstract model of an
"artificial psychedelic state." The point is not to model pharmacology or
neuroscience. The point is to study a cognitive state trajectory

\[
x(t)\in\mathbb{R}^8
\]

under a slowly changing vector of ten latent control axes

\[
\Theta=(P,E,R,C,A,S,G,M,T,N)
\]

and to look for phase transitions between stable, multistable, and chaotic
regimes.

This is not an LLM. There is no tokenizer, no training loop, and no external
API. It is a hand-configured nonlinear system plus numerical diagnostics. A
separate system-identification layer fits the one-step transition map from
simulated data; that layer is ridge regression, not neural-network training.

## Visual overview

```mermaid
flowchart TD
    subgraph DATA ["EEG evidence (streamed, not bundled)"]
        A["Ayahuasca, DMT and psilocybin recordings"] --> B["Scale-free feature extraction"]
        B --> C["features/features.csv"]
    end

    subgraph MODEL ["Abstract dynamical system"]
        M["8-process ring simulator<br/>10 latent control axes"] --> R["Sweep the (E, C) plane"]
        M --> D["Dynamical diagnostics"]
    end

    C --> F["Regularized correspondence fit<br/>free axes: P, E, C, A, S, N"]
    M --> F
    F --> V["Fitted control vectors"]
    R --> G["Regime map"]
    D --> T["Bifurcation, recovery, mechanism,<br/>causality, Koopman, information"]
    V --> I["Interpretation: correspondence, not pharmacology"]
    G --> I
```

### EEG correspondence fit

![Ayahuasca fit: empirical versus simulator effects and prior-to-fitted controls](docs/figures/fit.png)

The committed run uses the 16-subject ayahuasca dataset (ρ = 0.94, R² = 0.88).
The left panel compares empirical EEG effects with the scaled simulator
effects; the right panel shows the literature prior and the fitted control
vector, marking EEG-constrained axes in red and fixed axes in grey. Psilocybin
and DMT are added when the NEMAR extraction runs on the VM.

### Control-space regime map Φ(C, E)

![Regime map over the full (E, C) plane: stable, multistable and chaotic regions](docs/figures/regime_map.png)

Full 15×15 sweep of the true dynamics (seed 42): each cell is labelled stable,
multistable, or chaotic from multi-start attractor analysis and the largest
Lyapunov exponent. The stable island forms a band around `E ≈ 0.36–0.50`, and
stronger coupling `C` pushes the chaotic region back toward multistability.

<details>
<summary><b>More dynamical diagnostics</b> — recovery, bifurcation, mechanism, causality, Koopman, information</summary>

<br>

**Critical slowing down**

![Recovery time and fraction recovered as exploration E varies](docs/figures/recovery.png)

Recovery time after a perturbation δ = 0.1 along exploration `E`. Near
`E = 0.50` recovery slows by 18.5× before the dynamics stop returning.

**Bifurcation diagram**

![Bifurcation diagram of attractor observable S versus coupling C](docs/figures/bifurcation.png)

Attractor observable `S` sampled across coupling `C` (four branches per value,
median overlaid). Broad scatter marks oscillatory or chaotic attractors; the
branches collapse to one smooth fixed-point branch at higher coupling.

**Mechanism of the association transition**

![Association transition, single-module coupling ablations, and mechanism-axis interventions](docs/figures/mechanism.png)

The 8-module system and 4-module reconstruction both synchronize near the
linear boundary `C* = 0.4918`. Restricting coupling to one module moves the
transition to lower `C*` but never removes it; freezing single mechanism axes
shifts `C*` by varying amounts.

**Causal interventions**

![Novelty thresholds, coupling-by-exploration association, difference-in-differences, and E* thresholds](docs/figures/causal.png)

Sweeping `E` at fixed `C` and `R` shows novelty appearing at an exploration
threshold; difference-in-differences contrasts quantify the coupling,
recurrence and exploration interactions.

**Koopman spectrum**

![EDMD spectrum, unit-circle crossing, slow-mode growth, and period-4 destabilizing mode](docs/figures/koopman.png)

Extended dynamic mode decomposition locates the unit-circle crossing at
`C* ≈ 0.4919` without using the Jacobian, matching the linear reference
`C* = 0.4918`; the destabilizing mode is the period-4 ring pattern.

**Information flow**

![Information flow, integration/segregation, predictability, and mutual-information matrix](docs/figures/information.png)

Mutual information, transfer entropy and graph measures across the coupling
transition, plus the MI matrix at `C = 0.50` showing the period-4 phase
structure.

</details>

## Empirical grounding

The qualitative structure and the drug-named profiles are anchored in a
mega-analysis of acute psychedelic effects on resting-state functional
connectivity:

> Girn, M., Doss, M. K., Roseman, L. et al. An international mega-analysis of
> psychedelic drug effects on brain circuit function. *Nature Medicine* **32**,
> 1543–1554 (2026). https://doi.org/10.1038/s41591-026-04287-9

The extracted dataset table (11 datasets, 5 drugs, 3 continents, 5 countries,
273 unique participants, 560 connectomes) and the structured findings live in
`src/psychedelic_sim/data/`. The paper's 67 references are reproduced in
[`docs/references.md`](docs/references.md). Print the extracted summary with:

```bash
py -3 simulate.py --literature
```

EEG/wave recordings related to classic psychedelics are not bundled in the
repository. Their locations are recorded in
`src/psychedelic_sim/data/EEG_SOURCES.json`; load them with
`psychedelic_sim.literature.load_eeg_sources()`. The recorded datasets
include PsiConnect (OpenNeuro `ds006110`), the ayahuasca
`Acute Biphasic Effects` dataset (Harvard Dataverse), the ketamine
spontaneous-EEG dataset (Zenodo), the inhaled-DMT natural-settings
dataset (NeMAR), the DMT EEG-fMRI dataset (GitHub), and the psilocybin
microdosing dataset (OSF).

The psilocybin, DMT and ayahuasca datasets can be streamed and reduced to a
scale-free feature table with `scripts/fetch_features.py`; those features can
then be used to fit six of the ten control axes. See
[Fit to real EEG](#fit-to-real-eeg-fit) and
[`docs/fit_method.md`](docs/fit_method.md). LSD and mescaline remain
unfitted and stay at their literature priors.

Core cross-drug signature reported by the paper:

- **Between network:** increased coupling between transmodal association
  networks (default, frontoparietal, limbic) and unimodal/heteromodal
  sensorimotor networks (visual, somatomotor, dorsal attention), with
  subnetwork specificity.
- **Within network:** weak-to-moderate, selective reductions — not the
  widespread "disintegration" reported by some single-site studies.
- **Subcortical:** increased caudate/putamen coupling with sensorimotor
  cortex; thalamic effects weak and inconsistent; cerebellar coupling altered.

| Drug | Datasets | Connectomes | Reported profile |
|---|---|---|---|
| Psilocybin | 6 | 106 | close to the all-drug average; near-identical to LSD |
| LSD | 4 | 119 | near-identical to psilocybin; prominent subcortical effects |
| DMT | 1 | 16 | largest response; amplified all-drug pattern |
| Mescaline | 1 | 31 | broadly similar but more selective/attenuated |
| Ayahuasca | 1 | 9 | most idiosyncratic; reduced between-network FC without GSR |

### From networks to control axes

The paper directly motivates three directions: lower precision (`P`), lower
recurrent feedback (`R`), and higher cross-module coupling (`C`). Ayahuasca is
the exception to the coupling direction. The remaining axes encode the
computational-phenomenology map and are not measured by the paper.

| Control | Direction | Motivation |
|---|---|---|
| `P` prediction precision | ↓ | relaxed precision weighting / flattened hierarchy |
| `R` recurrence | ↓ | selective within-network decoupling |
| `C` cross-module coupling | ↑ | transmodal–unimodal integration; ayahuasca is the exception |
| `E` exploration | ↑ | phenomenological |
| `A` attention selectivity | ↓ or context-dependent | phenomenological |
| `S` self-model stability | ↓ | phenomenological |
| `G` grounding | ↓ | phenomenological |
| `M` memory persistence | ↓ or context-dependent | phenomenological |
| `T` temporal integration | ↓ or context-dependent | phenomenological |
| `N` noise / perturbation | ↑ | phenomenological, off by default |

Drug profiles combine the paper's qualitative ordering (DMT strongest;
LSD ≈ psilocybin; mescaline intermediate; ayahuasca idiosyncratic) with the
state map below:

| Profile | P | E | R | C | A | S | G | M | T | N |
|---|---|---|---|---|---|---|---|---|---|---|
| Psilocybin | 0.28 | 0.82 | 0.50 | 0.78 | 0.50 | 0.25 | 0.50 | 0.50 | 0.50 | 0.00 |
| LSD | 0.28 | 0.80 | 0.75 | 0.82 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.00 |
| DMT | 0.35 | 0.93 | 0.76 | 0.92 | 0.50 | 0.50 | 0.18 | 0.50 | 0.62 | 0.00 |
| Mescaline | 0.55 | 0.50 | 0.50 | 0.62 | 0.66 | 0.50 | 0.80 | 0.50 | 0.50 | 0.00 |
| Ayahuasca | 0.34 | 0.70 | 0.38 | 0.36 | 0.50 | 0.45 | 0.45 | 0.45 | 0.58 | 0.00 |

The mapping from group-level fMRI effects to the ten abstract controls is an
interpretive analogy, not a fitted model.

### Brain-data cross-check (`--brain`)

`--brain` uses the extracted paper records directly (the repository contains
the extracted dataset table and structured findings from the rsfMRI
mega-analysis; no raw EEG/wave recordings are bundled). It maps each paper
drug to the simulator profile that encodes its reported profile, then
runs the information-flow analysis at each profile's own control vector.
It checks two qualitative expectations from the paper:

- `C` goes up (between-network coupling increases) for psilocybin, LSD,
  DMT and mescaline; ayahuasca is the documented exception (`C` down).
- The `C` ordering follows the paper's response ordering: DMT > LSD ≈
  psilocybin > mescaline > ayahuasca (idiosyncratic).

```bash
py -3 simulate.py --brain
```

The per-drug output reports the paper metadata (datasets, connectomes,
reported summary) together with the information metrics (mean MI, local
MI, global MI, transfer entropy, entropy rate, dynamic flag) measured on
the profile's own trajectory, plus the profile axes and the paper's core
signature.

Findings (seed 42): the direction and ordering checks pass for all five
drugs. Four of the five profile trajectories are dynamic; the mescaline
control vector settles quickly (all information metrics 0,
`dynamic=no`), so its row is flagged as non-dynamic.

### Fit to real EEG (`--fit`)

The optional fit replaces the interpretive profile values with values
constrained by real drug-versus-placebo EEG effects. It is deliberately
modest about what EEG can identify:

- `scripts/fetch_features.py` streams one recording at a time from NEMAR or
  Harvard Dataverse, computes nine scale-free features, appends a row to a
  resumable CSV, and deletes the raw data unless `--keep-raw` is given.
- The fit standardises each feature by the between-subject variability of the
  placebo condition, standardises the simulator by its response over a design
  of control vectors, and searches for the control vector whose effect
  *pattern* best matches the empirical one.
- Six axes are fitted when their feature is available (`P`, `E`, `C`, `A`,
  `S`, `N`). `G`, `M`, `R` and `T` stay at the literature prior. Ayahuasca has
  no time-domain features, so its `C` is also fixed.

```bash
python -m pip install -e ".[eeg]"
python scripts/fetch_features.py --dataset all --output features/features.csv
psychedelic-sim --fit --fit-input features/features.csv --fit-out outputs/fit
```

The fit writes `fit.json` (vectors, effects, gain, correlation, R²,
identifiability) and `fit.png` (empirical versus simulated effect patterns and
the prior-to-fitted control vector). The
search maximises the signed correlation between the two effect patterns, and
R² is the squared correlation of the optimally scaled patterns. A near-zero R²
with a negative correlation means the toy system produces the opposite
pattern; this is reported rather than hidden. The fitted vectors are a
correspondence result, not a pharmacological measurement. The full method,
windows, weights and caveats are in
[`docs/fit_method.md`](docs/fit_method.md).

The committed `outputs/fit/` is the 16-subject ayahuasca run (ρ=0.94,
R²=0.88); it is reproducible from the committed feature table without
downloading the spectra. Running the NEMAR extraction adds psilocybin and DMT
and replaces that artifact with the three-drug fit.

## State and parameters

The cognitive state is the eight altered processes:

```text
x = [S, PE, SM, AT, AF, RF, EN, GI]
```

| Symbol | Process |
|---|---|
| `S` | sensory precision weighting |
| `PE` | prediction-error processing |
| `SM` | self-model stability |
| `AT` | attention |
| `AF` | association formation |
| `RF` | recurrent feedback |
| `EN` | entropy / uncertainty |
| `GI` | global integration |

The ten latent controls are:

| Axis | Low | High | Role in the vector field |
|---|---|---|---|
| `P` predictive precision | uncertain | rigid | damping `(0.5+P)(1.2-0.6M)` |
| `E` exploration | exploit | explore | forcing `0.8+10(E-0.5)` |
| `R` recurrence | feed-forward | recurrent | feedback gain `0.5(R-0.5)` |
| `C` cross-module coupling | modular | globally coupled | diffusion gain `0.5(C-0.5)` and process bias |
| `A` attention selectivity | diffuse | narrow | advection gain `0.8+0.4A` |
| `S` self-model stability | fragmented | persistent | damps/excites the `SM` component |
| `G` grounding | internally generated | sensory constrained | pulls transmodal processes toward the senses |
| `M` memory persistence | transient | persistent | slows damping as `M` rises |
| `T` temporal integration | fragmented | continuous | time scale `0.5+T` |
| `N` noise / perturbation | deterministic | stochastic | additive `sqrt(dt)` noise |

The neutral baseline is `P=E=R=C=A=S=G=M=T=0.5`, `N=0`.

## Vector field

The model is a Lorenz-96-inspired ring with parameter-dependent forcing,
damping, recurrence, diffusion, self-model stabilization, sensory grounding,
and a bias term from the parameter-to-process coupling map:

\[
\dot{x}_i =
\frac{
A_{\text{eff}}\,(x_{i+1}-x_{i-2})x_{i-1}
-D_{\text{eff}}\,x_i
+R_{\text{eff}}\,(x_{i-1}-x_i)
+C_{\text{eff}}\,(x_{i+1}+x_{i-2}-2x_i)
+F_{\text{eff}}
+\beta_i(\Theta)
+\gamma_i(x,\Theta)
}{T_{\text{eff}}}
\]

Indices are cyclic. `γ_i` collects the self-model and grounding terms. The
noise axis enters after the deterministic step:

\[
x(t+\Delta t)=\operatorname{RK4}(x(t))+\;0.35\,N\,\sqrt{\Delta t}\,\xi,
\qquad \xi\sim\mathcal{N}(0,1)
\]

when an RNG is supplied. The coefficients are resolved from `Theta`:

```text
A_eff = 0.8 + 0.4 * A
D_eff = (0.5 + P) * (1.2 - 0.6 * M)
F_eff = 0.8 + 10 * (E - 0.5)
R_eff = 0.5 * (R - 0.5)
C_eff = 0.5 * (C - 0.5)
T_eff = 0.5 + T
bias  = 0.25 * K @ (2 Theta - 1)
self  = -0.8 * (S - 0.5) * x_SM        # on the SM component only
ground= 0.6 * (G - 0.5) * (sensory - x_i)  # on transmodal components
noise = 0.35 * N * sqrt(dt) * xi       # after each RK4 step, if RNG supplied
```

`E` drives the forcing and is the main bifurcation knob. `P`, `M`, `A`, `R`,
`C`, `S`, `G`, and `T` reshape damping, advection, recurrence, diffusion,
self-stability, grounding, and the time scale. `N` is an additive
perturbation channel; it is inactive unless an RNG is passed to the integrator,
so deterministic analyses keep `N=0`.

`K` is the 8×10 process-by-axis coupling matrix in `coupling.py`. The `N`
column is zero because noise enters the dynamics directly.

## Computational-phenomenology map

The named state profiles implement this map:

| State | Axis perturbation | Expected qualitative regime |
|---|---|---|
| Baseline | none | stable attractors |
| LSD-like | P↓, E↑, C↑, R↑ | hyper-associative |
| Psilocybin-like | P↓, S↓, E↑, C↑* | attractor destabilization |
| DMT-like | E↑, C↑, R↑, G↓ | rapidly reorganizing generative dynamics |
| Mescaline-like | sensory gain ↑, C↑* | perceptual amplification |
| Salvia-like | S↓, T↓ | self-model fragmentation |
| Ketamine-like | C↓ between selected systems | dissociation |
| MDMA-like | social weighting ↑, threat weighting ↓ | social-affective amplification |
| Dream-like | G↓, E↑, M↓ | internally generated world |
| Meditative-like | A↓, R↓, S↑ | reduced cognitive dynamics |
| Mania-like | E↑, P↓, M↓ | runaway associative exploration |
| OCD-like | R↑, M↑, E↓ | pathological attractor locking |
| Flow-like | A↑, G↑, E↓ | highly stable task attractor |

\* The added `C↑` for psilocybin and mescaline is the paper’s cross-drug
between-network signature. Ayahuasca is the low-coupling exception.

`ayahuasca` is an additional paper-specific profile with reduced cross-module
coupling. Print the full map and every profile's control-space coordinates:

```bash
py -3 simulate.py --phenomenology
```

## The experiment

The default run:

1. Holds the baseline theta briefly.
2. Ramps `theta` from baseline to the `intense` profile.
3. Holds the peak long enough for chaotic exploration.
4. Ramps back to a multistable settling region.
5. Holds the settling region.

At fixed theta checkpoints it:

- starts many initial conditions,
- integrates each to its endpoint,
- clusters the endpoints to estimate the number of attracting states,
- estimates the largest Lyapunov exponent,
- classifies the regime as `stable`, `multistable`, or `chaotic`,
- records transitions between regimes.

After the return phase it compares the final state with a control trajectory
that never went through the chaotic peak. If they settle into different
attractor clusters, the run reports a **new attractor after chaos**.

## System identification: estimate the state-space map

Comparing individual trajectories answers a weak question: did this run look
right? A stronger question is whether the control-dependent map itself can be
recovered from data. Treat the simulator as a data-generating process:

\[
x_{t+1}=F(x_t,\Theta_t)+\epsilon_t
\]

and collect one-step transitions `(x_t, Theta_t) -> x_{t+1}` while resampling
`Theta` every ten steps. The resampling matters: 200 trajectories with a fixed
`Theta` give only 200 points in a ten-dimensional control space. Changing
`Theta` inside each trajectory gives roughly ten times the control coverage.

Fit the linear-in-parameters polynomial map

\[
\hat F(x,\Theta)=x+\Phi(x,\Theta)W
\]

where `Phi` contains all monomials up to degree three in the eight states, the
ten controls, and the inverse time scale `1/(0.5+T)`. `W` is estimated by
ridge regression. Fitting the increment `x_{t+1}-x_t` directly makes the
near-identity part of the discrete map exact, which matters at
`dt = 0.01`.

The fit reports two different \(R^2\) values. Next-state \(R^2\) is dominated
by the large static component of \(x\) and is therefore flattering. Increment
\(R^2\) is the honest near-identity metric. A free-running rollout RMSE on
held-out trajectories is a third check.

```bash
py -3 simulate.py --sysid
```

Default output (200 trajectories x 100 steps, `Theta` resampled every 10
steps, degree 3, 16,000 train / 4,000 test transitions, seed 42):

```text
System identification
==============================================================
map degree        : 3
features          : 1540
train transitions : 16000
test transitions  : 4000
one-step RMSE     : 0.000688
one-step R^2      : 0.999999
increment R^2     : 0.999475
rollout RMSE      : 0.009791
```

### Control-space regime map

The identified map `F_hat` implements the same interface as the true dynamics,
so it can be passed to the attractor and Lyapunov diagnostics. `--map` runs
the same multi-start analysis on both maps over an `(E, C)` plane, holding the
other eight axes at baseline:

```bash
py -3 simulate.py --map
py -3 simulate.py --map --map-grid 7 --map-e-range 0.4 0.9 --map-c-range 0.4 0.9
py -3 simulate.py --map --format json --out outputs/regime_map.json
```

Default 5x5 result (seed 42):

```text
True dynamics
        C=0.45 C=0.55 C=0.65 C=0.75 C=0.85
E=0.45     .       .       .       .       .
E=0.55     M       M       M       M       M
E=0.65     M       M       M       M       M
E=0.75     #       #       M       M       M
E=0.85     #       #       M       M       M

Identified dynamics
        C=0.45 C=0.55 C=0.65 C=0.75 C=0.85
E=0.45     .       .       .       .       .
E=0.55     M       M       M       M       M
E=0.65     #       M       M       M       M
E=0.75     #       #       M       M       M
E=0.85     #       #       #       M       M

Legend: . stable   M multistable   # chaotic
Regime agreement : 23/25 (92%)
```

The two mismatches are false-positive chaos on the multistable/chaotic
boundary. The stable region and the ordering
stable -> multistable -> chaotic with increasing `E` are recovered; the
identified map slightly over-extends chaos at high `E` and `C`. That is a
property of the polynomial approximation, not a claim about the simulator.

The default map takes roughly two minutes: it identifies the dynamics once,
then runs the full attractor analysis at 25 grid points for both systems.

The run also renders a heatmap of both grids (true vs. identified) and writes
it next to the JSON export:

```bash
py -3 simulate.py --map --format json --out outputs/regime_map.json
# -> outputs/regime_map.json   # structured regime-map payload
# -> outputs/regime_map_42.png  # heatmap figure (true / identified dynamics)
```

The figure uses one color per regime (`.` stable, `M` multistable, `#` chaotic)
with a legend, and is saved as a PNG for further analysis.

### The full phase diagram Φ(C, E)

Sweeping only one axis gives a slice. Slicing both control axes at once gives
the whole phase diagram: at every pair `(C_i, E_j)` the system is settled from
several initial conditions, the attracting set is clustered, and the Lyapunov
exponent decides the label. The result is a map

\[
\Phi(C,E) \to \{\text{stable},\ \text{multistable},\ \text{chaotic}\}.
\]

To afford a fine full-range grid, `--map-dynamics true` skips identification
and sweeps only the true dynamics, which roughly halves the cost per point:

```bash
py -3 simulate.py --map --map-grid 15 \
  --map-e-range 0.0 1.0 --map-c-range 0.0 1.0 --map-dynamics true
```

`--map-dynamics both` (the default) keeps the true-vs-identified comparison,
and prints both panels plus the agreement score. With `true` only a single
panel is printed, followed by a census of how the 225 grid points split across
the three regimes. JSON export keeps the same shape minus the identification
block.

Full-range result (15x15, E and C from 0.00 to 1.00, seed 42, ~13 minutes):

```text
True dynamics
        C=0.00 C=0.07 C=0.14 C=0.21 C=0.29 C=0.36 C=0.43 C=0.50 C=0.57 C=0.64 C=0.71 C=0.79 C=0.86 C=0.93 C=1.00
E=0.00     #       #       #       #       #       #       #       M       M       #       M       M       M       M       M
E=0.07     #       #       #       #       #       #       #       M       M       M       M       M       M       M       M
E=0.14     #       #       #       #       M       M       #       M       M       M       M       M       M       M       M
E=0.21     #       #       #       #       #       M       M       M       M       M       M       M       M       M       M
E=0.29     #       #       #       M       M       M       M       M       M       M       M       M       M       M       M
E=0.36     M       M       M       M       M       M       M       M       M       M       .       .       .       .       .
E=0.43     .       .       .       .       .       .       .       .       .       .       .       .       .       .       .
E=0.50     M       M       M       M       M       M       M       .       .       .       .       .       .       .       .
E=0.57     #       #       #       #       M       M       M       M       M       M       M       M       M       M       M
E=0.64     #       #       #       #       #       #       #       M       M       M       M       M       M       M       M
E=0.71     #       #       #       #       #       #       #       #       #       M       M       M       M       M       M
E=0.79     #       #       #       #       #       #       #       #       #       M       M       M       M       M       M
E=0.86     #       #       #       #       #       #       #       #       #       #       #       M       M       M       M
E=0.93     #       #       #       #       #       #       #       #       #       #       M       M       M       M       M
E=1.00     #       #       #       #       #       #       #       #       #       #       #       #       #       M       M

Legend: . stable   M multistable   # chaotic

Regime census (true dynamics)
  stable      :   28 ( 12.4%)
  multistable :  106 ( 47.1%)
  chaotic     :   91 ( 40.4%)
```

Reading the map:

- **Stability is a band in `E`, not a corner.** The stable island sits at
  `E ≈ 0.36–0.50`: `E = 0.43` is stable across every coupling value, and the
  island widens with `C` (`E = 0.36` is stable only for `C ≥ 0.71`, `E = 0.50`
  only for `C ≥ 0.50`). Away from that band the dynamics destabilize in both
  directions.
- **Coupling is stabilizing.** For every row the `chaotic → multistable`
  boundary moves to higher `C` as `E` grows: at `E = 0.57` chaos extends to
  `C = 0.21`, at `E = 0.71` to `C = 0.57`, at `E = 1.00` to `C = 0.79`. Strong
  cross-module coupling pulls a would-be chaotic point back into a
  multistable one.
- **Chaotic zone.** Chaos dominates the low-`C` left edge of the plane: for
  `E ≤ 0.29` and `E ≥ 0.57` the `C = 0.00` column is chaotic, and the chaotic
  band widens rightward as `E` grows. It also fills the low-`E`, low-`C`
  corner. Roughly 40% of the plane is chaotic, 47% multistable, 12% stable.
- **Multistability is the connective tissue** between the stable island and
  the chaotic region — it is never absent from the transition, which is why a
  coarse 5x5 grid saw almost only `M` in the mid-range.

The default 5x5 map is a zoom on the `E, C ∈ [0.45, 0.85]` sub-block and
reproduces the same ordering, so the full diagram is consistent with the
smaller sweep, the recovery sweep (slow return near `E ≈ 0.5`) and the
bifurcation diagram (band collapse near `C ≈ 0.5`).

Caveat: this is system identification on **simulated** transitions. It shows
that the state-space organization is recoverable from the model's own
transition data. It is not an empirical fit to the paper's fMRI data, and the
polynomial is not a neural network.

## Critical slowing down: perturbation recovery

A regime map says *where* the attractors are. It does not say how quickly the
system gets back to one after a kick. Near a bifurcation resilience is lost:
the same kick takes longer to relax, so the recovery time

\[
\tau(\delta,\Theta)
\]

rises. That is critical slowing down, a classic early-warning signal.

The `--recovery` mode makes this operational. At each value of a swept axis it

1. settles the system onto an attractor,
2. copies the settled state into a perturbed and an unperturbed **twin**,
3. kicks the perturbed copy by `delta` along a random unit direction,
4. integrates both copies in parallel and tracks their separation
   \(d(t)=\lVert x_a(t)-x_b(t)\rVert\),
5. reports the first time \(d(t)\le\text{tolerance}\cdot\delta\) as `tau`,
   plus the exponential decay rate from a log-linear fit of \(d(t)\) and the
   amplification ratio \(\max_t d(t)/\delta\).

The twin comparison cancels drift of a not-yet-converged reference state, so
the measured `tau` reflects the perturbation relaxation, not the settling
transient.

```bash
py -3 simulate.py --recovery
py -3 simulate.py --recovery --recovery-axis C --recovery-range 0.2 0.9 --recovery-grid 9
py -3 simulate.py --recovery --recovery-perturb 0.05 --recovery-trials 6
py -3 simulate.py --recovery --format json --out outputs/recovery.json
```

Default output (E from 0.40 to 0.60, 9 points, 4 kicks per point,
`delta=0.1`, seed 42):

```text
Critical slowing down - perturbation recovery sweep
==============================================================
axis            : E
perturbation    : 0.1
tolerance       : 0.1
settle steps    : 3000
max steps       : 10000
trials / point  : 4

  E       tau(thr)  tau(e-fold)   decay/s  max|x|/d  recovered
  0.400      2.835        1.237     0.809      1.00      4/4
  0.425      2.510        1.090     0.917      1.00      4/4
  0.450      3.285        1.371     0.729      1.00      4/4
  0.475      6.340        2.231     0.448      1.00      4/4
  0.500     46.430        3.224     0.310      1.00      3/4
  0.525          -        6.751     0.148      1.00      0/4
  0.550      6.235        2.685     0.372      1.04      2/4
  0.575          -        8.075     0.124      1.29      0/4
  0.600          -        3.264     0.306      1.31      0/4

Longest recovery : tau=46.430 at E=0.500
Slowing factor   : 18.50x (max/min recovery time)
```

The recovery time climbs from ~2.5 time units at `E=0.425` to ~46 at
`E=0.500` (an 18.5x slowdown), then the system crosses the stability boundary:
at `E=0.525` no trial relaxes within the 100-time-unit budget, and by
`E=0.575`+ the kick grows instead of decaying (`max|x|/d > 1`). The e-fold
times show the same rise toward the boundary. This is the textbook
critical-slowing-down pattern.

The sweep also writes a two-panel figure: recovery time against the swept axis
(with the peak marked) over the fraction of trials that recovered. For the
default `E` range the interesting structure is the stability boundary near
`E ~ 0.50`: the settled fixed point there has an eigenvalue whose real part is
close to zero (max Re λ ≈ −0.011), so recovery is dramatically slower than at
`E = 0.40`, and beyond ~`0.52` the kick grows instead of decaying. Because the
system is deterministic, the trend is a property of the vector field rather
than of the RNG; changing `--seed` only changes the kick directions.

Caveat: recovery time is measured on the abstract simulator, not on measured
brain data. The warning-sign logic is the standard dynamical-systems one, but
the numbers are model-relative.

## Bifurcation diagram

A regime map classifies the attractor landscape; a recovery sweep measures
resilience. A bifurcation diagram shows how the *attractor state itself*
changes with one control axis. Pick one axis \(\theta_i\) and one scalar
observable \(y\), then sweep:

\[
y^*(\theta_i).
\]

At every axis value the system is settled from several initial conditions
(branches) and then sampled over a window. Scattering (axis value, observable)
gives the classical picture:

- one point per value → stable fixed point,
- repeated bands → periodic orbit,
- a broad cloud → chaotic or strongly oscillating attractor,
- separated levels → multistability.

```bash
py -3 simulate.py --bifurcation
py -3 simulate.py --bifurcation --bifurcation-axis E --bifurcation-range 0.40 0.90
py -3 simulate.py --bifurcation --bifurcation-observable SM --bifurcation-grid 60
py -3 simulate.py --bifurcation --format json --out outputs/bifurcation.json
```

The observable can be one process (`S`, `PE`, `SM`, `AT`, `AF`, `RF`, `EN`,
`GI`) or the aggregates `mean` and `norm`. The branches are integrated as a
batch, so a 40-value, 4-branch sweep is cheap. The run prints a per-slice
min / median / max / spread table and writes a scatter figure
(`outputs/bifurcation_<axis>_<seed>.png`) with the median trace overlaid.

Default output (C from 0.05 to 0.90, 40 values, observable `S`):

```text
Bifurcation diagram - attractor observable vs control axis
==============================================================
axis            : C
observable      : S
branches        : 4
settle steps    : 4000
samples         : 120 every 5 steps

  C          y_min   y_median     y_max    spread
  0.050     0.6806     1.1930    1.5704    0.8897
  0.094    -0.5818     1.2093    1.3658    1.9476
  0.159    -0.2134     0.2151    1.5334    1.7468
  0.224     0.1272     1.1280    1.4517    1.3244
  0.290     0.0846     0.4267    1.3302    1.2456
  0.355     0.2483     0.8093    1.2943    1.0459
  0.421     0.4512     0.9225    1.1973    0.7461
  0.464     0.7211     0.8954    1.0234    0.3023
  0.486     0.8399     0.8843    0.9346    0.0947
  0.508     0.8760     0.8872    0.9026    0.0266
  0.529     0.8855     0.8886    0.8931    0.0076
  0.551     0.8882     0.8890    0.8902    0.0020
  0.617     0.8903     0.8904    0.8904    0.0000
  0.704     0.8935     0.8935    0.8935    0.0000
  0.813     0.8995     0.8995    0.8995    0.0000
  0.900     0.9056     0.9056    0.9056    0.0000

Widest spread   : 1.9476 at C=0.094
```

Low `C` shows the interesting structure: the trace is a broad band (spread up
to 1.95 at `C ≈ 0.09`) with separated levels, i.e. oscillatory or chaotic
attractors plus multistability. The band narrows steadily and collapses at
`C ≈ 0.49–0.53` (spread 0.095 → 0.008 → 0.002), after which the diagram is a
single smooth fixed-point branch rising from `y* ≈ 0.889` to `0.906` at
`C = 0.90`. That is the same stability boundary that shows up as slow recovery
in the perturbation sweep; the bifurcation diagram shows *where* the attractor
sits, the recovery sweep shows *how fast* it gets there. The figure
`outputs/bifurcation_C_42.png` renders the scatter with the per-slice median
drawn over it.

Caveat: as with every mode here, this is the abstract simulator, not measured
brain data.

## Reverse-engineering the transition: hyper-association

The phase map says *where* the regime changes. The `--mechanism` mode asks
*why*. It treats `C` as an intervention lever and runs a four-step protocol:
find the transition, perturb one mechanism at a time, ablate components, then
reconstruct the smallest system that still transitions.

Operational definition: hyper-association is the collapse of cross-module
differences onto one shared trajectory. Let

\[
D(x)=\left\langle \frac{\operatorname{std}_i(x_i)}{|\operatorname{mean}_i(x_i)|}\right\rangle,
\qquad
\mathcal{A}(x)=\frac{1}{1+D(x)}.
\]

`D = 0` and `A = 1` mean every module carries the same value; larger `D`
means the modules have decoupled. The average runs over samples.

```bash
py -3 simulate.py --mechanism
py -3 simulate.py --mechanism --mechanism-range 0.40 0.60 --mechanism-grid 13
py -3 simulate.py --mechanism --mechanism-starts 6 --mechanism-settle 8000
py -3 simulate.py --mechanism --format json --out outputs/mechanism.json
```

### Step 1: locate the transition

In the vector field `C` enters only as the diffusion coefficient

\[
c = \tfrac{1}{2}(C-\tfrac{1}{2})
\]

on the ring Laplacian \(x_{i+1}+x_{i-2}-2x_i\). The uniform state
\(x_i^*=F_{\text{eff}}/D_{\text{eff}}\) has a circulant Jacobian, so spatial
Fourier mode \(k\) grows at

\[
\lambda_k(C)=\lambda_k(0)-c\,\mu_k,
\qquad
\mu_k=2-e^{i\theta_k}-e^{2i\theta_k},
\qquad
\theta_k=\frac{2\pi k}{8}.
\]

At baseline the least-damped mode is \(k=2\) with
\(\lambda_2(0)=-0.011111\) and \(\operatorname{Re}\mu_2=+3\), giving the exact
linear stability boundary

\[
C^*=\frac{1}{2}+\frac{\lambda_2(0)}{3\cdot\tfrac{1}{2}}
=0.49259
\]

for the pure ring. The full model adds the `C`-dependent parameter bias, which
moves the boundary to **`C* = 0.4918`**. Below `C*` the uniform state is
unstable and the system breaks into a spatial period-4 pattern
\(x_i=x_{i+4}\); above it the pattern is damped and the modules synchronize.

Default run (C from 0.40 to 0.60, 13 values, 4 starts per point):

```text
least-damped mode lambda_2(0) : -0.011111
Laplacian mode Re mu_2        : +3.000
linear stability boundary C*  : 0.4918

      C  association  differentiation       regime  attractors
  0.400        0.722            0.385  multistable           3
  0.417        0.747            0.340  multistable           3
  0.433        0.774            0.292  multistable           3
  0.450        0.806            0.241  multistable           2
  0.467        0.850            0.176  multistable           2
  0.483        0.915            0.093       stable           1
  0.500        0.970            0.031       stable           1
  0.517        0.992            0.008       stable           1
  0.533        0.997            0.003       stable           1
  0.550        0.996            0.004       stable           1
  0.567        0.994            0.006       stable           1
  0.583        0.993            0.007       stable           1
  0.600        0.992            0.008       stable           1
```

The association midpoint (0.469) is earlier than `C*` because the order
parameter is already high inside the patterned regime; it is not the
bifurcation point. The coarse regime label can also switch slightly before
`C*`, since a single spatially patterned attractor still counts as "stable".
The exact Jacobian boundary, the bifurcation diagram (spread collapses at
`C ≈ 0.49–0.53`), and the recovery sweep all agree on the same threshold.

### Step 2: perturb one component

Split the diffusion by process with a per-row mask. "Leave-one-out" sets one
module's coupling weight to zero; "leave-one-in" keeps only one module
coupled. Re-locate `C*` after each intervention:

```text
ablation               C*     shift            status
leave-out S        0.4904   -0.0013        transition
leave-out PE       0.4904   -0.0013        transition
leave-out SM       0.4904   -0.0013        transition
leave-out AT       0.4904   -0.0013        transition
leave-out AF       0.4904   -0.0013        transition
leave-out RF       0.4904   -0.0013        transition
leave-out EN       0.4904   -0.0013        transition
leave-out GI       0.4904   -0.0013        transition
only S             0.2705   -0.2213        transition
only PE            0.2602   -0.2315        transition
only SM            0.1723   -0.3195        transition
only AT            0.1842   -0.3076        transition
only AF            0.2493   -0.2424        transition
only RF            0.2721   -0.2196        transition
only EN            0.2579   -0.2339        transition
only GI            0.1791   -0.3127        transition
```

Removing any single module changes `C*` by only 0.0013. The unstable mode is
distributed across the whole ring, so **no single process is a necessary
cause**. Conversely, restricting coupling to one module still transitions but
at `C* ≈ 0.17–0.27`: **no single process is sufficient** to reproduce the
full threshold either.

### Step 3: freeze individual mechanism axes

Attention (`A`), memory persistence (`M`), recurrence (`R`), self-model
stability (`S`), grounding (`G`), and predictive precision (`P`) are frozen at
their extremes while `C` is swept:

```text
axis    value       C*     shift            status
A         0.0   0.3419   -0.1499        transition
A         1.0   0.6420   +0.1502        transition
M         0.0   0.0846   -0.4072        transition
M         1.0        -         -   always unstable
R         0.0   0.6440   +0.1523        transition
R         1.0   0.3289   -0.1628        transition
S         0.0   0.5344   +0.0427        transition
S         1.0   0.4550   -0.0368        transition
G         0.0   0.6678   +0.1760        transition
G         1.0   0.2955   -0.1962        transition
P         0.0        -         -   always unstable
P         1.0        -         -     always stable
```

The mechanisms are not equal:

- **Memory persistence is the strongest tuner.** Suppressing `M` drops `C*`
  to 0.085; high `M` leaves the uniform state unstable at every coupling, so
  there is no stability boundary left to cross.
- **Grounding is next strongest** (±0.19), followed by **attention and
  recurrence** (±0.15), then **self-model stability** (±0.04).
- **Predictive precision gates stability itself.** At `P = 0` the uniform
  state is unstable at every coupling; at `P = 1` it is stable at every
  coupling. Precision removes the transition rather than shifting it.

Every intervention that leaves a transition moves `C*` rather than destroying
the mechanism, which is what a collective mode predicts: the axes reshape the
damping of the `k=2` mode but do not replace it.

### Step 4: reconstruct the minimal model

Replace the eight process modules with a ring of `n` nodes that keeps the same
local vector field and the same Laplacian, then relocate `C*`:

```text
nodes        C*     shift            status   matches
2             -         -     always stable     False
3             -         -     always stable     False
4        0.4926   +0.0008        transition      True
5        0.5750   +0.0833        transition     False
6        0.4889   -0.0029        transition      True
8        0.4926   +0.0008        transition      True
```

A **4-node ring is the minimal reconstruction**. It carries the same `k=2`
spatial mode and reproduces both the exact threshold (`C* = 0.4926`, within
0.001 of the full model) and the nonlinear behavior (multistable below, one
synchronized state above, association midpoint 0.472, regime change 0.475).
Two- and three-node rings have no such mode, so they have no transition; five
nodes still transition but at a different `C*`; six and eight nodes match.

**Conclusion.** The stable → hyper-associative transition is a symmetry
breaking of a collective ring mode, not the failure of any one module. `C`
sets the damping of the \(k=2\) mode; when that damping crosses zero the
uniform state gives way to a period-4 pattern, and further coupling collapses
the pattern into a single shared trajectory. The minimal model is a four-node
ring with the same local field.

The run also writes `outputs/mechanism_42.png`, a three-panel figure showing
the association curve for the full and 4-node systems, the leave-one-in `C*`
bars, and the mechanism-axis sensitivity ranking.

Caveats: all numbers are model-relative. The association index is an
order parameter defined here, the regime labels come from a finite ensemble of
initial conditions, and `C*` is exact only for the uniform state's linear
stability boundary. The intervention results describe this abstract vector
field, not measured brain data.

## Causal interventions: does coupling cause novelty?

Two axes can move together without one causing the other. A regression of
novelty on coupling would not settle the question. The simulator is a
structural model, so we can intervene directly: set an axis externally, hold
every other axis fixed, and re-integrate from the same initial conditions.

The ten controls are exogenous knobs with no parents inside the model, so
clamping an axis is exactly a do-intervention:

```text
do(C = c):  theta[C] = c, every other axis fixed
```

This is stronger than an observational regression because the intervention
breaks the usual "which variable would have changed anyway" ambiguity. The
causal content is in the response of the downstream state to the clamp.

Two outcomes are measured on the settled trajectory:

- **association** `A = 1/(1+D)`, the same order parameter as the mechanism
  study; one means every module follows the same trajectory.
- **novelty** `N = mean ||x(t+Δ) − x(t)|| / mean |x|`, the mean normalized
  speed of the trajectory. A fixed point has `N = 0`; a periodic or chaotic
  attractor has `N > 0`. This is a proxy for ongoing state change, not a
  semantic claim about creativity.

### Design

A two-level factorial over `C`, `E` and `R`:

```text
do(C) in {0.45, 0.55}
do(E) in {0.46, 0.56}
do(R) in {0.35, 0.65}
```

All other axes stay at the neutral baseline. Every cell starts from the same
six random initial conditions (common random numbers), settles for 6000
steps, and is sampled 200 times. A separate `E` sweep from 0.46 to 0.58
locates the exploration threshold `E*` at which novelty first exceeds 0.01.

```bash
py -3 simulate.py --causal
py -3 simulate.py --causal --causal-c-levels 0.45 0.55 \
  --causal-e-levels 0.46 0.56 --causal-r-levels 0.35 0.65
py -3 simulate.py --causal --causal-starts 8 --causal-settle 8000
py -3 simulate.py --causal --format json --out outputs/causal.json
```

For each outcome `Y` the causal effect of coupling at fixed `E, R` is

\[
\Delta_C Y(E,R)=Y(do(C=c_2),E,R)-Y(do(C=c_1),E,R).
\]

The interaction is the difference-in-differences

\[
I_{CE}= \big[\Delta_C Y(E_{\text{hi}})\big]
     - \big[\Delta_C Y(E_{\text{lo}})\big],
\]

the discrete analogue of \(\partial^2 Y/\partial C\,\partial E\). Dividing
by the level spacing gives a local mixed derivative.

### Default result (seed 42)

Intervention cells:

```text
      C     E     R   association    novelty  differentiation
   0.45  0.46  0.35         0.935     0.0000            0.069
   0.45  0.46  0.65         0.936     0.0000            0.068
   0.45  0.56  0.35         0.526     0.1405            0.900
   0.45  0.56  0.65         0.583     0.1075            0.714
   0.55  0.46  0.35         0.946     0.0000            0.058
   0.55  0.46  0.65         0.942     0.0000            0.061
   0.55  0.56  0.35         0.579     0.1306            0.726
   0.55  0.56  0.65         0.635     0.0963            0.574
```

Causal main effects:

```text
outcome       factor      Delta Y      dY/dx
association   C           +0.0302    +0.3022
association   E           -0.3586    -3.5864
association   R           +0.0276    +0.0922
novelty       C           -0.0053    -0.0528
novelty       E           +0.1188    +1.1877
novelty       R           -0.0168    -0.0561
```

The main effect of `C` on novelty is small and negative, but that average
hides a sign flip. The conditional causal effects of coupling are:

```text
      E     R   Delta association   Delta novelty
   0.46  0.35             +0.0105         -0.0000
   0.46  0.65             +0.0059         -0.0000
   0.56  0.35             +0.0528         -0.0099
   0.56  0.65             +0.0517         -0.0112
```

Interaction terms:

```text
outcome       factors           I     d2Y/dxdy   detail
association   CxE         +0.0441      +4.4107   R=0.35:+0.0423  R=0.65:+0.0459
association   CxR         -0.0029      -0.0952   E=0.46:-0.0046  E=0.56:-0.0011
association   ExR         +0.0577      +1.9231   C=0.45:+0.0559  C=0.55:+0.0595
association   CxExR       +0.0035      +1.1756
novelty       CxE         -0.0106      -1.0560   R=0.35:-0.0099  R=0.65:-0.0112
novelty       CxR         -0.0007      -0.0220   E=0.46:+0.0000  E=0.56:-0.0013
novelty       ExR         -0.0337      -1.1220   C=0.45:-0.0330  C=0.55:-0.0343
novelty       CxExR       -0.0013      -0.4398
```

Exploration thresholds:

```text
      C     R       E*           status     novelty at ends
   0.45  0.35   0.4886         crossing      0.000 -> 0.162
   0.45  0.65   0.4956         crossing      0.000 -> 0.129
   0.55  0.35   0.4946         crossing      0.000 -> 0.154
   0.55  0.65   0.4988         crossing      0.000 -> 0.121
```

### What the intervention shows

- **Coupling does not cause novelty.** Below the exploration threshold,
  `do(C=0.45 → 0.55)` changes novelty by `0.0000`. Above it, the same
  intervention *reduces* novelty by about 0.01. The interaction is
  `I_CE = −0.0106` (normalized `−1.056`). The causal effect exists, but it is
  conditional and has the opposite sign to the naive "coupling causes
  novelty" story.
- **Exploration is what creates novelty.** The main effect of `E` is
  `+0.1188`, and `E* ≈ 0.49–0.50` for every `(C, R)` pair. Novelty is
  essentially zero below that threshold and large above it.
- **Coupling becomes associative only above the threshold.** The causal
  effect of `C` on association is `+0.008` at `E=0.46` and `+0.052` at
  `E=0.56`, with `I_CE = +0.0441` (normalized `+4.41`). At low exploration
  the system is already nearly synchronized, so coupling has little room to
  act. Once exploration has destabilized the uniform state, coupling pulls
  the modules back together.
- **Recurrence damps novelty above the threshold.** `E×R` is `−0.0337`:
  high recurrence reduces novelty more at high `E` than at low `E`. It also
  pushes `E*` slightly upward (0.4886 → 0.4956 at `C=0.45`). `C×R` and the
  three-way term are small.

This is the difference between a correlation and a causal interaction.
Coupling and novelty can be associated in a sweep, but the intervention
shows that the effect of coupling is gated by exploration: zero below the
threshold, negative on novelty above it, and strongly positive on
association above it.

The run writes `outputs/causal_42.png`, a four-panel figure with the novelty
threshold curves, the association curves, the interaction bars, and the
`E*(C, R)` points.

Caveats: the two-level factorial estimates a local mixed difference, not a
global nonlinear derivative; the normalized value is the contrast divided by
the level spacing. Novelty is a trajectory-speed proxy, not a semantic
measure of creativity. Association is ill-conditioned when the mean state is
near zero (around `E ≈ 0.42`), so the causal design brackets the threshold
at `E = 0.46–0.58` rather than sampling that point. As with every mode here,
the numbers describe the abstract simulator, not measured brain data.

## Koopman analysis: which mode is destabilising?

The nonlinear map

\[
x_{t+1}=F(x_t)
\]

is hard to read directly. Koopman analysis looks for observables \(g(x)\)
on which the induced map is approximately linear:

\[
g(x_{t+1}) \approx K\,g(x_t).
\]

The eigenvalues of \(K\) describe the modes: multipliers inside the unit
circle decay, multipliers on the circle are marginal, and a multiplier
crossing the circle is a stability change. The `--koopman` mode estimates
\(K\) from simulated one-step pairs with extended dynamic mode decomposition
(EDMD) and tracks the spectrum as coupling \(C\) varies.

### Design

The state is centred on the uniform fixed point \(x^*\) and the observables
are built from the fluctuation \(y=x-x^*\):

```text
degree 1:  g(y) = [ y_0, ..., y_7 ]
degree 2:  g(y) = [ y, y_i y_j for i <= j ]       # 44 observables
```

Centring removes the constant mode and the collinearity between the constant
and the near-constant module levels. One-step pairs are drawn from a Gaussian
ball of radius 0.01 around the fixed point; EDMD needs pairs \((y, F(y))\),
not a single long trajectory. The tail 30% of the pairs is held out, so a
flexible dictionary cannot hide nonlinearity by interpolating the training
data.

Two spectra are reported:

- **fundamental** — eigenvalues of the operator fitted on the linear
  observables \(y\). These are the modes that move the state itself. This is
  the spectrum used to locate the transition.
- **extended** — eigenvalues of the degree-2 operator. A polynomial
  dictionary also contains *harmonic* modes: if \(\phi\) has multiplier
  \(\lambda\), then \(\phi^2\) has multiplier \(\lambda^2\). The largest
  extended modulus is therefore not the physical perturbation growth rate.
  It measures how much curvature the dictionary captured, not a second
  instability.

For each fundamental multiplier \(\lambda\),

\[
\text{growth} = \frac{\log|\lambda|}{dt}, \qquad
\text{frequency} = \frac{\arg\lambda}{dt}.
\]

A negative growth rate is a decaying mode, a positive rate is an unstable
mode, and the magnitude of the frequency gives the local oscillation period.
The eigenvector is projected onto the ring's spatial Fourier basis to name
the wavenumber.

```bash
py -3 simulate.py --koopman
py -3 simulate.py --koopman --koopman-range 0.40 0.60 --koopman-grid 25
py -3 simulate.py --koopman --koopman-degree 1
py -3 simulate.py --koopman --koopman-radius 0.005 --koopman-samples 3000
py -3 simulate.py --koopman --format json --out outputs/koopman.json
```

### Default result (seed 42)

At each coupling value the fundamental operator is fitted from 1500 one-step
pairs; held-out error is about \(1.4\times10^{-4}\).

```text
      C     rho(K)     growth    jac rho  top |lambda|      freq   k   ext rho
   0.40  1.0012345   +0.12338  1.0012356     1.0012345    0.8234   2 1.0024689
   0.42  1.0010040   +0.10035  1.0010112     1.0010040    0.8346   2 1.0020129
   0.43  1.0007877   +0.07874  1.0007868     1.0007877    0.8453   2 1.0015743
   0.45  1.0005587   +0.05586  1.0005624     1.0005587    0.8562   2 1.0011204
   0.47  1.0003380   +0.03379  1.0003379     1.0003380   -0.8667   2 1.0006844
   0.48  1.0001125   +0.01124  1.0001134     1.0001125   -0.8772   2 1.0002212
   0.50  0.9998945   -0.01055  0.9998889     0.9998945   -0.8885   2 0.9998883
   0.52  0.9996644   -0.03357  0.9996644     0.9996644   -0.8999   2 0.9996637
   0.53  0.9994422   -0.05580  0.9994398     0.9994422   -0.9108   2 0.9994393
   0.55  0.9992141   -0.07862  0.9992153     0.9992141   -0.9221   2 0.9992147
   0.57  0.9989915   -0.10090  0.9989908     0.9989915    0.9327   2 0.9989902
   0.58  0.9987726   -0.12281  0.9987662     0.9987726    0.9437   2 0.9987656
   0.60  0.9985400   -0.14610  0.9985417     0.9985400    0.9540   2 0.9985411
```

The data-driven crossing is

```text
data-driven C* (rho crosses 1) : 0.4919
Jacobian reference C*          : 0.4918
shift relative to reference    : +0.0002
destabilising spatial mode     : k=2
```

The fundamental multiplier matches the exact step-map Jacobian to about
\(10^{-6}\), and the crossing reproduces the analytic boundary
\(C^*=0.4918\) without using the Jacobian. The unstable side has
\(\rho>1\); the stable side has \(\rho<1\); growth changes sign at the
crossing.

Nearest the transition (the grid value \(C=0.5\)) the leading fundamental
modes are:

```text
rank    |lambda|     growth      decay      freq    period   k
1      0.9998945   -0.01055    94.7651   -0.8885    7.0718   2
2      0.9998945   -0.01055    94.7651    0.8885    7.0718   2
3      0.9972837   -0.27200     3.6765   -1.5169    4.1420   1
4      0.9972837   -0.27200     3.6765   +1.5169    4.1420   1
```

### What the spectrum shows

- **One mode is marginal.** The leading pair is a complex-conjugate
  \(k=2\) mode with \(|\lambda|=0.99989\) and a damping time of about 95 time
  units. The next pair, \(k=1\), decays about 25 times faster (3.7 time
  units). The transition is the slow \(k=2\) mode crossing the unit circle,
  not a collective rearrangement of the whole spectrum.
- **The mode is the period-4 ring pattern.** Its eigenvector is concentrated
  on wavenumber 2; on 8 modules that is the pattern that repeats every four
  indices, exactly the pattern found by the mechanism ablation. The Koopman
  analysis identifies it from data alone.
- **Critical slowing down is visible without a perturbation experiment.**
  The growth rate goes from \(+0.123\) at \(C=0.40\) to \(-0.146\) at
  \(C=0.60\) and passes through zero at \(C^*\). The magnitude is the
  continuous-time Lyapunov rate of the slow mode.
- **The harmonic check is exact.** The extended radius is the square of the
  fundamental radius: \(1.0012345^2=1.0024708\) against an extended value of
  \(1.0024689\). That is the signature of polynomial observables, not a new
  physical mode. The quadratic dictionary does improve the held-out error
  from \(1.4\times10^{-4}\) to \(5.2\times10^{-6}\), so it captures real
  curvature while its top eigenvalue stays a harmonic.

The run writes `outputs/koopman_42.png`, a four-panel figure with the
fundamental eigenvalues and unit circle, \(\rho(K)\) against \(C\) together
with the Jacobian reference, the slow-mode growth rate, and the leading mode
shape across modules.

Caveats: this is a *local* operator estimated in a small ball around the
uniform fixed point, not a global Koopman operator of the post-transition
attractor. The degree-1 operator is a data-driven linearisation; the degree-2
operator captures curvature but its spectrum contains harmonics, so only the
fundamental spectrum is used for stability. A larger sampling radius mixes
in more curvature and biases the crossing; the default radius 0.01 keeps the
bias near \(2\times10^{-4}\) in \(C^*\). The frequency is the imaginary part
of the local multiplier, not evidence of a limit cycle. As with every mode
here, the numbers describe the abstract simulator.

## Information flow across the transition

The Koopman mode says which linear pattern destabilises. The information
analysis asks a complementary question: how do modules share and transmit
state information as coupling crosses `C*`?

For each `C` the system is settled and a trajectory is sampled. From the
trajectory it estimates pairwise mutual information `I(X_i; X_j)`, directed
lagged information `I(X_i^t; X_j^{t+1})`, transfer entropy
`TE_{i->j} = I(X_i^t; X_j^{t+1} | X_j^t)`, per-module entropy rate
`H(X_j^{t+1}|X_j^t)`, total correlation, and simple graph summaries (local
ring-neighbour MI vs non-local MI, contiguous-ring modularity, participation
coefficient). Estimates use quantile binning in bits.

```bash
py -3 simulate.py --information
py -3 simulate.py --information --info-range 0.40 0.60 --info-grid 9
py -3 simulate.py --information --info-e 0.56        # dynamic regime scan
py -3 simulate.py --information --format json --out outputs/information.json
```

The default scan uses `E=0.50`, so it crosses the same coupling boundary as
the mechanism/Koopman analyses (`C* = 0.4918`).

### Default result (seed 42, E=0.50)

```text
      C    meanMI   localMI  globalMI   balance        TC        TE     Hrate       Q    partic
   0.40    1.7248    1.4393    1.8390    0.1219   18.1219    0.1549    0.4786 -0.0307    0.2100
   0.43    1.7354    1.4285    1.8582    0.1307   18.1519    0.1523    0.4960 -0.0307    0.2097
   0.45    1.7885    1.4444    1.9261    0.1429   18.3871    0.1517    0.5135 -0.0302    0.2081
   0.47    1.8638    1.4419    2.0326    0.1700   18.5074    0.1532    0.5314 -0.0307    0.2092
   0.50    1.3646    0.3546    1.7686    0.6660   17.7574    0.0891    0.5014 -0.0309    0.1873
   0.53    1.2860    0.1141    1.7548    0.8779   17.7741    0.0904    0.4497 -0.0307    0.1741
   0.55    1.4391    0.3374    1.8798    0.6956   18.1212    0.1005    0.4173 -0.0304    0.1845
   0.57    1.5643    0.5714    1.9615    0.5488   18.3244    0.1035    0.3904 -0.0293    0.1908
   0.60    1.6622    0.7437    2.0296    0.4636   18.4974    0.1026    0.3619 -0.0299    0.1962
```

Around the transition (`C=0.47` below, `C=0.50` above):

```text
mean MI      1.8638 -> 1.3646   (d = -0.4992)
local MI     1.4419 -> 0.3546   (d = -1.0873)   # ring neighbours
global MI    2.0326 -> 1.7686   (d = -0.2639)
TE           0.1532 -> 0.0891   (d = -0.0640)
entropy rate 0.5314 -> 0.5014   (d = -0.0300), then falls to 0.3619 by C=0.60
```

The MI matrix at `C=0.50` shows the period-4 phase structure (values in bits):

```text
            S     PE     SM     AT     AF     RF     EN     GI
     S   3.000  0.366  2.586  0.359  3.000  0.366  2.586  0.359
    PE   0.366  3.000  0.349  2.548  0.366  3.000  0.349  2.548
    ...
```

Nodes separated by distance 2 or 4 share high MI (same phase of the period-4
pattern), while adjacent nodes (distance 1) share little.

### What the information structure shows

- **The transition is an information-structure reorganisation, not a simple
  local-to-global gain.** Below `C*` the attractor is the period-4 patterned
  state: non-adjacent modules in the same phase carry high MI, adjacent
  modules are weakly coupled. Crossing `C*` sharply reduces neighbour MI and
  transfer entropy.
- **Entropy rate falls after the transition.** As coupling increases past
  `C*`, the next state becomes more predictable from the current one
  (`0.531 -> 0.362`), consistent with the system moving toward a synchronised
  fixed point.
- **Integration is structured, not uniform.** The graph measures do not show
  a clean modularity/community split (`Q` stays near zero for contiguous ring
  partitions); the dominant structure is the dynamical phase pattern itself,
  visible in the MI matrix.

The run writes `outputs/information_42.png` (flow/graph/entropy-rate panels
and an MI heatmap) and `outputs/information_42.json`.

Caveats: MI/TE are finite-sample quantile-binned estimates (8 bins, 1200
samples), so small values near fixed points are noisy. The default scan uses
`E=0.50` to cross `C*`; with higher `E` (e.g. `--info-e 0.56`) the whole
0.40–0.60 range stays in the dynamic patterned regime and `C*` moves upward.
These are model-internal information measures, not empirical neural
connectivity.

## Run

```bash
py -3 simulate.py
```

Or install the package:

```bash
py -3 -m pip install -e ".[dev]"
psychedelic-sim
```

Add the EEG extra when fetching or fitting real recordings (MNE is only
needed for the NEMAR datasets):

```bash
py -3 -m pip install -e ".[eeg]"
```

Example with a shorter, faster analysis:

```bash
py -3 simulate.py --duration 120 --checkpoints 6 --n-starts 10 \
  --transient-steps 4000 --lyapunov-steps 1500
```

Run one of the named states:

```bash
py -3 simulate.py --profile dmt
py -3 simulate.py --profile ocd --settle-alpha 0.3
py -3 simulate.py --profile flow
```

Named states print their map perturbation and expected qualitative regime at
the top of the summary.

Add stochastic perturbation to a target profile:

```bash
py -3 simulate.py --profile lsd --N 0.15
```

Export the trajectory and phase landscape:

```bash
py -3 simulate.py --format csv --out outputs/experiment.csv
py -3 simulate.py --format json --out outputs/experiment.json
```

CSV exports two files:

```text
experiment.csv          # t, theta_* control columns, and x_* state columns
experiment_phases.csv   # fixed-theta phase landscape
```

JSON contains the summary, phase landscape, transitions, settling analysis,
and the recorded trajectory.

## Example output

The default run currently produces the intended route:

```text
Phase landscape (fixed-theta analysis):
  alpha      P       E       C      LLE       n   regime
   0.00   0.500   0.500   0.500   -0.0334    1   stable
   0.14   0.460   0.551   0.540   -0.0605   12   multistable
   0.29   0.420   0.603   0.580   -0.0139   14   multistable
   0.43   0.380   0.654   0.620   -0.0027   13   multistable
   0.57   0.340   0.706   0.660   +0.0549   13   chaotic
   0.71   0.300   0.757   0.700   +0.2173   15   chaotic
   0.86   0.260   0.809   0.740   +0.1724   16   chaotic
   1.00   0.220   0.860   0.780   +0.6288   16   chaotic

Detected transitions:
  stable -> multistable at alpha~0.07 (E~0.526, LLE -0.0334 -> -0.0605)
  multistable -> chaotic at alpha~0.50 (E~0.680, LLE -0.0027 -> +0.0549)

Final settling region:
  P=0.374  E=0.662  R=0.464  C=0.626  A=0.388  S=0.410  G=0.432  M=0.410  T=0.590  N=0.000
  regime       : multistable
  attractors   : 11
  LLE          : -0.0001
  control basin: #7
  final basin  : #10
  passed through chaos: YES
  new attractor after chaos: YES

Empirical grounding: Girn et al., Nat. Med. 32, 1543-1554 (2026)
  https://doi.org/10.1038/s41591-026-04287-9
```

The exact numbers depend on the seed and analysis settings. The summary table
shows `P`, `E`, and `C` — the three axes most directly motivated by the paper —
because `E` is the dominant forcing/bifurcation knob. CSV and JSON exports
include all ten control axes.

## Useful options

| Option | Meaning |
|---|---|
| `--profile` | target profile, default `intense`; also `baseline`, `mild`, `moderate`, `lsd`, `psilocybin`, `dmt`, `mescaline`, `salvia`, `ketamine`, `mdma`, `dream`, `meditative`, `mania`, `ocd`, `flow`, `ayahuasca` |
| `--start-profile` | starting profile, default `baseline` |
| `--duration` | total dimensionless time |
| `--dt` | RK4 integration step |
| `--checkpoints` | fixed-theta samples along the baseline→target sweep |
| `--n-starts` | initial conditions per attractor analysis |
| `--transient-steps` | steps discarded before endpoint clustering |
| `--lyapunov-steps` | tangent-space steps per Lyapunov probe |
| `--lyapunov-starts` | number of probes for the largest Lyapunov exponent |
| `--settle-alpha` | where to settle after the peak, as a fraction of the ramp |
| `--P ... --N` | override individual target axes |
| `--phenomenology` | print the state map and profile matrix, then exit |
| `--literature` | print the paper's datasets and findings, then exit |
| `--brain` | cross-check the paper's drug profiles against the simulator (information analysis at each profile), then exit |
| `--sysid` | identify the one-step map from simulated transitions, print the fit, then exit |
| `--map` | run the `(E, C)` regime map on both true and identified dynamics |
| `--map-grid` | grid points per map axis, default 5 |
| `--map-dynamics {both,true}` | compare both dynamics or sweep the true system only, default `both` |
| `--map-e-range LOW HIGH` | exploration range for `--map`, default 0.45 0.85 |
| `--map-c-range LOW HIGH` | coupling range for `--map`, default 0.45 0.85 |
| `--sysid-degree` | polynomial degree for `--sysid` and `--map`, default 3 |
| `--recovery` | measure perturbation recovery time along one axis (critical slowing down) |
| `--recovery-axis NAME` | control axis swept by `--recovery`, default `E` |
| `--recovery-range LOW HIGH` | axis range for `--recovery`, default 0.40 0.60 |
| `--recovery-grid` | number of axis values for `--recovery`, default 9 |
| `--recovery-perturb` | kick size `delta`, default 0.1 |
| `--recovery-tolerance` | return threshold as a fraction of `delta`, default 0.1 |
| `--recovery-settle` | settling steps before each kick, default 3000 |
| `--recovery-max-steps` | step budget before declaring no recovery, default 10000 |
| `--recovery-trials` | kicks per axis value, default 4 |
| `--bifurcation` | sweep one axis and scatter the attractor state (bifurcation diagram) |
| `--bifurcation-axis NAME` | control axis swept by `--bifurcation`, default `C` |
| `--bifurcation-range LOW HIGH` | axis range for `--bifurcation`, default 0.05 0.90 |
| `--bifurcation-grid` | number of axis values for `--bifurcation`, default 40 |
| `--bifurcation-observable NAME` | process name or `mean`/`norm`, default `S` |
| `--bifurcation-branches` | initial conditions per axis value, default 4 |
| `--bifurcation-settle` | settling steps before sampling, default 4000 |
| `--bifurcation-samples` | samples per branch, default 120 |
| `--bifurcation-sample-every` | steps between samples, default 5 |
| `--mechanism` | reverse-engineer the C-driven association transition with ablations and a minimal reconstruction |
| `--mechanism-range LOW HIGH` | coupling range for `--mechanism`, default 0.40 0.60 |
| `--mechanism-grid` | number of coupling values for `--mechanism`, default 13 |
| `--mechanism-starts` | initial conditions per coupling value, default 4 |
| `--mechanism-settle` | settling steps before sampling, default 6000 |
| `--causal` | run `do(C)`, `do(E)`, `do(R)` interventions and estimate interactions |
| `--causal-c-levels LOW HIGH` | `do(C)` levels, default 0.45 0.55 |
| `--causal-e-levels LOW HIGH` | `do(E)` levels, default 0.46 0.56 |
| `--causal-r-levels LOW HIGH` | `do(R)` levels, default 0.35 0.65 |
| `--causal-starts` | initial conditions per intervention cell, default 6 |
| `--causal-settle` | settling steps per cell, default 6000 |
| `--causal-samples` | trajectory samples per cell, default 200 |
| `--causal-threshold` | novelty threshold for `E*`, default 0.01 |
| `--causal-threshold-range LOW HIGH` | `E` range for the threshold sweep, default 0.46 0.58 |
| `--causal-threshold-grid` | `E` values in the threshold sweep, default 5 |
| `--koopman` | estimate the Koopman/EDMD operator across coupling and locate the unit-circle crossing |
| `--koopman-range LOW HIGH` | coupling range for `--koopman`, default 0.40 0.60 |
| `--koopman-grid` | number of coupling values for `--koopman`, default 13 |
| `--koopman-degree {1,2}` | observable degree, default 2 (degree 1 is the linear spectrum) |
| `--koopman-radius` | sampling radius around the fixed point, default 0.01 |
| `--koopman-samples` | one-step pairs per coupling value, default 1500 |
| `--koopman-modes` | fundamental modes reported per coupling value, default 4 |
| `--information` | measure MI, transfer entropy, entropy rate and graph structure across coupling |
| `--info-range LOW HIGH` | coupling range for `--information`, default 0.40 0.60 |
| `--info-grid` | number of coupling values for `--information`, default 9 |
| `--info-samples` | trajectory samples per coupling value, default 1200 |
| `--info-bins` | quantile bins for information estimates, default 8 |
| `--info-settle` | settling steps before sampling, default 4000 |
| `--info-e` | exploration level `E` during the information scan, default 0.50 (`-1` uses baseline) |
| `--fit` | fit control axes to EEG effect sizes and write `fit.json`/`fit.png`, then exit |
| `--fit-input PATH` | feature table for `--fit`, default `features/features.csv` |
| `--fit-out DIR` | output directory for `--fit`, default `outputs/fit` |
| `--fit-min-subjects` | minimum paired subjects per drug, default 3 |
| `--fit-sample-steps` | simulator samples per candidate, default 2000 |
| `--fit-regularization` | prior pull toward the literature profile, default 0.02 |

## Tests

```bash
py -3 -m unittest discover -s tests -v
```

Or with pytest after installing the dev extra:

```bash
py -3 -m pytest
```

## Project layout

```text
src/psychedelic_sim/
  dynamics.py     # continuous-time vector field, Jacobian, RK4, noise
  schedule.py     # slow theta interpolation and round-trip schedule
  attractors.py   # endpoint clustering and Lyapunov estimation
  experiment.py   # sweep, phase classification, settling comparison
  coupling.py     # 8x10 parameter -> process bias map
  params.py       # ten axes, target parameter dataclass
  profiles.py     # dose, phenomenology, and drug profiles
  brain.py        # cross-check of the paper's drug profiles against the simulator
  literature.py   # paper metadata, Table 1, findings, citation
  sysid.py        # transition collection, polynomial map, ridge identification
  regime_map.py   # Φ(C, E) phase diagram on true and identified dynamics
  recovery.py     # perturbation recovery time and critical slowing down
  bifurcation.py  # one-axis attractor-state bifurcation diagrams
  mechanism.py    # C-transition reverse engineering: ablation, axes, minimal ring
  causal.py       # do-interventions, difference-in-differences interactions, E*
  koopman.py      # EDMD spectrum, unit-circle crossing, destabilising mode
  information.py  # MI, transfer entropy, entropy rate, graph structure
  eeg_features.py # scale-free EEG and simulator features
  fitting.py      # regularised correspondence fit to EEG effect sizes
  data/           # datasets.csv and findings.json extracted from the paper; EEG_SOURCES.json for EEG/wave recording sources
  reporting.py    # summary, CSV, JSON
  cli.py          # command-line entrypoint
scripts/
  fetch_features.py  # stream NEMAR/Dataverse EEG, write a resumable feature CSV
cloud/
  oracle/            # Always Free provisioning and run scripts for the fit
docs/
  figures/        # curated README figures
  references.md   # the paper's 67 references
  fit_method.md   # EEG feature extraction and fitting method
```

## Disclaimer

This is an artistic and computational metaphor. The drug-named profiles and
parameter directions are inspired by the mega-analysis above. The optional
`--fit` mode constrains six axes to measured EEG effect patterns, but that is
a correspondence fit between scale-free descriptors, not a biophysical
inversion. The vector field does not model any real substance, medical
condition, or clinical process. The parameters are knobs in a toy dynamical
system, not measurements.
