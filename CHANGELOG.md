# Changelog

All notable changes to DRIADA will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Changed behaviour

- **Periodic discrete features get block-rotation shuffles** — a stimulus delivered on a fixed schedule (light, sound, electric stimulation) reproduces itself under a circular shift by its period, and shifts that differ by whole periods give the same surrogate, so circular shuffles carried the true relation and made responsive neurons non-significant. INTENSE now detects, for every discrete feature with at most 8 values, whether it is periodic: its maximal correlation with its own shifted copy (for a binary feature the absolute autocorrelation) comes back to 0.6 after the lobe around zero shift. The period is the shift that maps every state onto itself (for a cyclic protocol A -> B -> C the whole cycle). For a continuous signal paired with such a feature, the true value is unchanged, and every shuffle aligns the feature at the optimal delay and rotates it circularly inside each block of one period by its own random phase; MI is computed for all shuffles at once by the new `mi_cd_block_fft` in `driada.information.info_fft`. Phases are seeded by `seed` and the pair names, so cached, uncached and parallel runs agree. Block shuffles are implemented for `metric='mi'` with `mi_estimator='gcmi'`; with other metrics, and for discrete signals such as spikes, such pairs are not tested, with a warning, and are never reported significant; multivariate signals keep circular shifts. `compute_me_stats(periodic_null=True)` controls the rule; feature-feature and neuron-neuron significance keep circular shifts. Non-periodic features (bouts of behaviour, trial states, a jittered schedule), continuous and multivariate features are unchanged. `Experiment` and `add_feature` warn about periodic features with their period. New module `driada.experiment.periodic_shifts` with `feature_cycle_period`
- **Shuffles always land on valid shifts** — when rejection resampling did not find a valid shift for a shuffle within 100 rounds, the invalid shift was kept without notice. Such shuffles are now drawn from the valid shifts of their pair; a pair with no valid shift at all raises a warning that its p-value is not reliable. Results with few masked shifts are unchanged

## [1.2.2] - 2026-10-20

**Scripts of the eLife manuscript reproduce version 10.0 of the paper**

The library is unchanged; only `publications/elife` changes.

### Fixed

- **Cross-session stability figure runs on 1.2.1** — `supp_cross_session_stability.py` counted a neuron as selective only above an MI threshold that the INTENSE tables no longer support, and failed. A neuron-feature pair now counts as selective at p < 0.001 without a threshold on MI, as in the manuscript
- **Figure 5 states its feature representation** — `fig5_data.py` requests `representation="by_type"` explicitly, so the INTENSE results do not depend on the library default

### Changed

- **Figure 4 session script defaults match the manuscript** — `multisession_fig4_controls.py` now defaults to union symmetrisation of the k-NN graph, 10 random subsets and 3 circular-shift controls, the settings the manuscript was computed with; it previously defaulted to intersection, 20 and 5 and did not reproduce Figure 4A
- **Reverse analysis at stricter thresholds** — `multisession_fig4_controls.py` also reports the share of non-selective neurons among embedding-informative neurons at p < 0.01 and p < 0.001
- **Figures 3 and 4** — overlapping y labels removed from Figure 3A; Figure 4A whiskers are 95% confidence intervals over random subsets; the pies of Figure 4B use p < 0.001; the network cache folder of Figure 4C can be set by `DRIADA_ELIFE_NETWORK_CACHE`
- **Figures 3 and 4, display** — the eigenvalue histograms of Figure 4C are drawn on a log10(count + 1) scale, so that isolated eigenvalues below the bulk are visible; the legend of Figure 4C labels the merged head and body direction group `HD/BD`; the place-cell map of Figure 3B is scaled to its maximum
- **Figure 2C statistic has a script** — `fig2/fig2_circ_stats.py` computes the circular correlation between the Isomap angle and head direction and its circular-shift p-value, as described in Methods
- **Caches recomputed on 1.2.1** — Figure 4A-B, the session table, the autoencoder sweep and the INTENSE and VAE results of Figure 5; the network matrices of Figure 4C are from an earlier version, as the README states

## [1.2.1] - 2026-10-18

**Autoencoder fixes, working tutorial notebooks and documentation checks**

### Dimensionality reduction

- **Held-out frames reach the losses with their own external data and labels** — the autoencoder loaders reported the held-out frames by their position inside the held-out part, starting from zero, so `OrthogonalityLoss` with `external_data` and the `labels` of `ClassificationLoss` were looked up for frames shifted back by the length of the training part. Both loaders now yield frame indices in the full recording. Training batches are unchanged; in `flexible_ae` with these losses the held-out loss, and therefore the epoch kept as the best model, can change. Models trained without these losses are unaffected
- **`tc_vae` penalises total correlation against the product of marginals** — the `tc` term was log q(z) minus the log prior, which is total correlation plus dimension-wise KL, and the dimension-wise term was close to zero. The three terms are now the β-TCVAE decomposition of Chen et al. (2018): mutual information, total correlation against the product of the aggregate marginals, and dimension-wise KL against the prior, weighted by `alpha`, `beta` and `gamma`. With `beta` larger than `gamma`, the extra pressure now falls on dependence between latent axes only, not on the marginals' distance from the prior, so `tc_vae` embeddings and loss values change. With equal weights the loss is a sampled estimate of the KL term with the same expectation as before
- **Factor-VAE penalised nothing** — the `factor_vae` loss permuted whole rows of the batch instead of each latent dimension separately, so the "independent" codes had the same joint distribution as the real ones, and its discriminator was created inside the first loss call, after the optimizer, and was never trained. The returned term was the cross-entropy of a random untrained network and did not depend on how dependent the latent axes were. The loss now follows Kim & Mnih (2018): every latent dimension is permuted independently, the discriminator is built when the latent size is known and trained after each optimizer step by its own Adam optimizer (new `discriminator_lr`, default 1e-4) to tell codes from permuted codes, and the encoder is penalised with `gamma` times the mean logit difference, the discriminator estimate of the total correlation. The discriminator is not registered on the model, so it is absent from `model.parameters()` and `state_dict()` and is never updated by the autoencoder optimizer. Results with `factor_vae` change: the term can be negative, and its size follows `gamma` and the dependence between latent axes. Models without `factor_vae` train exactly as before
- **The best autoencoder epoch is really kept** — `ae`, `vae` and `flexible_ae` saved the best model as a shallow copy of `state_dict()`, whose tensors share storage with the live weights, so every later step changed the saved copy and the model returned at the end was the last epoch, not the one with the lowest held-out loss. The snapshots are deep copies now: whenever the last epoch was not the best, the returned model, its coordinates and `nn_loss` change to those of the best epoch
- **Extra losses of the classic autoencoder on held-out data** — with `add_mi_loss` or `add_corr_loss`, `ae` added the penalty of a held-out batch to the training loss, with the code of the last training batch, so the held-out loss never contained it and training crashed when the last training batch and a held-out batch differed in size. The penalties are now computed on the held-out batch and included in the held-out loss, which also changes the epoch chosen as the best
- **Known limitation of `factor_vae`** — the discriminator is not part of the model's `state_dict()`, so continuing to train a saved model starts a new discriminator

### Added

- **Documentation for NWB I/O and higher-order information measures** — API reference pages for `save_exp_to_nwb` / `load_exp_from_nwb` and for `total_correlation`, `dual_total_correlation`, `o_information` and their Gaussian copula estimators, listed in the README and the documentation index

### Fixed

- **Notebooks 05 and 06 run on driada 1.2 and matplotlib 3.11** — notebook 06 unpacks the `(similarity, kept_mask)` pair returned by `pairwise_jaccard_sparse` and passes `trim='min'`, so every neuron is kept and stays aligned with its module label; both notebooks set box plot tick labels with `set_xticks`, since `Axes.boxplot` no longer accepts `labels=`
- **Examples unpack five values from `compute_cell_feat_significance`** — the quick start, the INTENSE pipelines page and the integration page unpacked four and failed with "too many values to unpack"; the Returns section of the docstring states that the fifth value is always returned (None without disentanglement)
- **Doctests of the INTENSE pipelines API page pass** — the examples use the `event_N` features that `generate_synthetic_exp` creates instead of `d_feat_N`, and compare NumPy scalars through `bool()` so the expected output does not depend on the NumPy 2 repr (`np.True_`)
- **Documentation tests fail CI when they fail** — the doctest workflow names `quickstart.rst` and `installation.rst` (the bare names were not found) and no longer continues on error; `tools/run_doctests.py` handles Windows paths
- **Notebook links to the API reference** — nine links pointed at missing pages (`api/<module>/index.html`) or anchors
- **Module README examples** — the network README unpacks five values from `compute_cell_cell_significance` and builds the `Network` from the significance matrix; the integration README creates the embeddings it analyses and passes `n_shuffles_stage1`/`n_shuffles_stage2` instead of the unsupported `n_shuffles`
- **No `SyntaxWarning` on import under Python 3.12+** — three docstrings with reST backslash escapes are raw strings; the documentation tools read and write files as UTF-8

---

## [1.2.0] - 2026-10-15

**Type-based feature representations in INTENSE, now the default**

68 commits, 97 files changed since v1.1.0.

### Breaking changes

- **`pairwise_jaccard_sparse` returns a pair** — it returns `(jaccard, kept_mask)` instead of the similarity matrix, so code written for 1.1.0 must unpack the result. With the default `trim='adaptive'` graphs much smaller than the rest are dropped and the matrix covers only the graphs where `kept_mask` is True; `trim='min'` keeps every graph, as `trim_to_min=True` did (that argument is deprecated) (`738ab6f`)
- **`pynwb` is a required dependency** — installing driada also installs `pynwb` and its dependencies (`hdmf`, `h5py`) for the NWB I/O (`94b5d67`)
- **`ClassificationLoss` takes `hidden_dim` as its third positional argument** — the signature is `ClassificationLoss(num_classes, code_dim, hidden_dim=None, weight=1.0)`; a weight passed positionally in third place is now taken as `hidden_dim`, so pass `weight` by keyword (`eb0de37`)

### Changed behaviour

- **`representation='by_type'` is the default in `compute_cell_feat_significance`** — features are replaced by their type-based representations before the analysis, so **feature names in the results change**: a continuous linear feature `speed` is reported as `speed_quad`, a circular `headdirection` (previously `headdirection_2d`) as `headdirection_harm2`, a two- or three-component linear feature `place` as `place_quad`; discrete features keep their names. The derived features are added to `exp.dynamic_features`. To get the previous names and values, pass `representation='raw'`. The representations are applied only with `metric='mi'` and `mi_estimator='gcmi'`; other metrics and the KSG estimator use the features as they are. `compute_embedding_selectivity` keeps analysing embedding components as they are (`3612f59`)
- **`run_intense_analysis.py` uses `by_type` by default** — with `--metric mi` the tool runs the type-based representation and writes to the `by_type` subfolder of `--output-dir`; `--representation raw` gives the previous analysis and writes to `--output-dir` itself, as before. With other metrics the default is `raw` (`3612f59`)
- **Place vs zone rule in `run_intense_analysis.py`** — a neuron selective to both place and a discrete zone is a zone cell (`place-<zone>`) when the peak of its main place field lies in the zone (`--zone-rule place_field`, the new default). The decision is taken on the occupancy-normalised activity map, so it no longer depends on how long the animal stays in the zone. The previous rule is available as `--zone-rule top_activity`; `--zone-rule information_share` decides by the zone's share of the neuron's position information and merges nothing (`c879c48`)
- **Cross-session tables threshold the information above the chance level** — `tools/neuron_database` compares the 0.04-bit threshold with `me_excess` instead of `me` (`configs.MI_THRESHOLD_ON = 'excess'`), in `apply_significance_filters` and in aggregate features, so the threshold means the same in recordings of different length. Tables without `me_excess` raise an error that names the backfill tool; `mi_column='me'` gives the previous behaviour. MI tables keep `me` and gain `<session>_excess` columns
- **k-NN graphs are symmetrized by union** — `ProximityGraph` connects two points if either is among the other's neighbours, as sklearn does; the previous mutual-neighbour rule is available as `'intersection'`. Affects graph-based embeddings (Isomap, Laplacian eigenmaps, diffusion maps) and geodesic dimension (`377b5a4`)
- **Population recurrence graphs of different sizes** — `population_recurrence_graph` and `pairwise_jaccard_sparse` reconcile graph sizes with `trim='adaptive'` by default (`738ab6f`)

### INTENSE features

- **Type-based feature representations** — `representation='by_type'` makes non-monotone tuning (a peak in the middle of the range, axis tuning, a place field in the centre of the arena) visible to GCMI: linear 1D feature -> `[x, (x - c)^2]`, circular feature -> first two harmonics, linear feature with 2 or 3 components -> full quadratic expansion (5 or 9 dimensions). New module `driada.intense.representations`. When the default feature set is used, derived features are replaced by their sources, so each feature is tested once (`41785af`)
- **FFT path for wider MultiTimeSeries** — the FFT MI engine handles MultiTimeSeries up to d=36 (previously d<=3), covering the harmonic and quadratic representations; MI between MultiTimeSeries of unequal dimension no longer raises a broadcast error (`9888bf2`, `7f249f7`, `053fb17`)
- **Chance level of every pair** — INTENSE statistics carry `me_null`, the mean of the metric over the pair's shuffles, and `me_excess = me - me_null` (may be negative). An MI estimate on a finite recording is positive for unrelated signals, more so for short recordings, autocorrelated signals and multi-component features; `me_excess` removes that offset. Significance, p-values and `me` are unchanged. `tools/selectivity_dynamics/backfill_chance_level.py` adds the two values to the tables of results saved earlier, from the stored shuffles, without recomputation
- **Derived names in plots** — `plot_neuron_feature_pair` and `plot_neuron_feature_density` accept the name of a type-based representation and plot its source feature (`3612f59`)

### INTENSE bug fixes

- **Singular covariance at d=3** — the closed-form FFT path for three-component MultiTimeSeries returned a constant finite MI for linearly dependent components; it now raises like d=2 and d>=4 (`21eb527`)
- **FFT MTS regularization** — the singularity guard uses the eigenvalue ratio instead of an absolute determinant threshold, which rejected valid high-dimensional inputs (`053fb17`)
- **Conditional MI with a discrete variable** — the Gaussian conditional entropy is computed from the residual covariance, removing large negative values (clipped to zero) when the conditioning variable is nearly constant within a state (`766a1f3`)
- **Anti-selective removal for derived representations** — `remove_anti_selective` judges a type-based representation by its source feature, so a linear feature is filtered the same way in both modes (`630f193`)
- **Dropped multifeature components** — disentanglement falls back to the pre-built aggregate when a positional component was dropped as degenerate, instead of aborting the session (`3b0738b`)
- **Feature-feature default set** — `compute_feat_feat_significance` with the default feature set skips derived representations left by an earlier INTENSE run (`3612f59`)

### Analysis tool (`tools/run_intense_analysis.py`)

- **`--representation`** — `by_type` or `raw`; disentanglement filters run on source feature names, so existing rules apply unchanged (`038ae13`)
- **`--zone-rule`** — `place_field`, `information_share` or `top_activity` (`c879c48`)
- **Zones that lose at a place-zone merge are removed** — when place and a zone were merged into `place-<zone>`, the other zones of the neuron stayed in its labels: the decisions against them named `place` or the merged zone, which had already left the neuron. A cell merged with `object2` kept a stray `objects` label. They are now removed at the merge, in the `place_field` and `top_activity` rules
- **Several zones per neuron in the `place_field` rule** — every zone that holds the main place field is merged with place (`place-object3` and `place-corners` for a field on an object standing in a corner); before, only the zone covering the largest part of the field was merged and the others were dropped
- **`--zone-masks-dir`: zones from geometric masks in the `place_field` rule** — a zone can be given as a raster mask of the arena (`<session>_zones_cm.npz`) instead of the frames where its indicator is on; a map bin then belongs to the zone when the mask covers more than half of its area. The indicators follow another point of the body than the activity map (an object indicator is set by the nose, the map is built from the body centre), so the indicator-based zone of an object is a ring around it. Only the mask of the session itself is used; a session without one is analysed by the indicators with a warning, and a mask whose arena floor does not hold the trajectory is refused. New in `tools/selectivity_dynamics/filters.py`: `zone_mask_share`, `load_zone_masks`, `find_zone_mask`, the `zone_share` argument of `place_field_in_zone` and `zone_masks` of `place_field_filter`. Without masks the results are unchanged
- **Cross-session analysis (`tools/neuron_database`)** — features of type-based representations are loaded under their plain names (`place_quad` as `place`, `headdirection_harm2` as `headdirection_2d`), so configs and aggregates such as `any place` keep working on `by_type` results
- **`--seed`** — seed for the tie-breaking noise and INTENSE shuffles (default 42); runs with the same seed give identical results (`69a97fb`)
- **TRACE experiment config** — trace conditioning sessions (`Trace_*_*.npz`) are dispatched without spatial features or specific filters (`82e9834`)

### Reproducibility

- **Seeded tie-breaking noise** — `load_exp_from_aligned_data`, `Experiment` and `aggregate_multiple_ts` accept `seed`; the small noise added to calcium traces and aggregated features is drawn from streams derived from it, so INTENSE results are identical between runs. Without a seed the noise still differs between runs, but `aggregate_multiple_ts` no longer draws it from the global NumPy generator: `np.random.seed` no longer makes it reproducible, and calling it no longer advances the global random stream. Pass `seed` instead (`3082956`)
- **Seeded correlated test data is the same on every platform** — `create_correlated_gaussian_data` draws through the symmetric square root of the correlation matrix instead of `np.random.multivariate_normal`, whose factor is not unique for repeated eigenvalues and differed between numpy builds (Windows wheels of numpy 2.5). The values for a given seed change on every platform (`6efc9b2`)

### Information theory

- **Higher-order measures** — `total_correlation`, `dual_total_correlation` and `o_information` for MultiTimeSeries (new module `driada.information.higher_order`), with Gaussian copula estimators `tc_gg`, `dtc_gg`, `o_info_gg` (`71288b1`, `16d3e60`, `f588920`, `05a6deb`, `5d3c4aa`)

### Dimensionality reduction

- **Isomap embeds the graph as built** — graph geodesics are embedded directly (classical MDS) instead of being passed to sklearn's Isomap, which rebuilt a k-NN graph on them and dropped edges of union-symmetrized graphs (`3bbfff0`)
- **Isomap on repeated eigenvalues** — the embedding is computed with ARPACK and a fixed starting vector; sklearn's default dense solver could return no eigenvalues on OpenBLAS builds when a repeated eigenvalue sat on the boundary of the requested range, which hop-count geodesics of unweighted graphs produce (`219f355`)
- **Explicit parameter groups** — `get_embedding(method=..., g_params=...)` keeps explicit `g_params`, `e_params` and `m_params` instead of replacing them by the method defaults (`fffea6e`)
- **ClassificationLoss MLP head** — optional `hidden_dim` adds a two-layer classifier (`eb0de37`)

### Experiment

- **NWB I/O** — `save_exp_to_nwb` and `load_exp_from_nwb`; loading no longer pollutes `sys.modules`, DRIADA metadata is stored in scratch, neuron centers in explicit columns (`94b5d67`, `a913658`)
- **Event SNR in dB** — the decibel event-SNR implementation, shadowed by an alias, is callable as `get_event_snr_db`; `get_event_snr` remains an alias of `get_wavelet_snr` (`802175e`)
- **Pre-computed wavelet SNR** — `metrics['wavelet_snr']` pre-fills the cache read by `get_wavelet_snr` (`a708a37`)

### Recurrence analysis

- **`tau_method` and `max_dim`** — exposed in `recurrence_graph`, `population_recurrence_graph`, `estimate_embedding_dim`, `takens_embedding` and `ordinal_partition_network` (`66ed25a`)

### Other

- **matplotlib >= 3.9** — network drawing uses the `mpl.colormaps` registry instead of the removed `matplotlib.cm.get_cmap` (`86c1f6f`)
- **Neuron database tools** — retention and enrichment exports scoped to matched pools (`70ebbf7`)
- **README** — rewritten around cross-scale integration, with an architecture diagram and links to the API pages (`44e0bd6`, `ec50a37`)

---

## [1.1.0] - 2026-03-15

**Recurrence analysis module and INTENSE improvements**

68 commits, 136 files changed, 12,017 insertions, 1,118 deletions since v1.0.0.
2,052 tests passing on Linux, macOS, Windows (Python 3.9-3.13).

### Recurrence analysis (new module)

Full nonlinear time series analysis toolkit in `driada.recurrence`:

- **`RecurrenceGraph`** — k-NN and epsilon-ball recurrence graphs with Theiler window exclusion, inheriting from Network for full spectral/community analysis
- **`VisibilityGraph`** — horizontal (O(N) monotone stack) and natural visibility graphs for amplitude-structure analysis
- **`OrdinalPartitionNetwork`** — ordinal rank-pattern transition networks with permutation entropy for temporal ordering analysis
- **`compute_rqa`** — recurrence quantification analysis extracting DET, LAM, ENTR, and 7 other measures from diagonal/vertical line structures
- **`estimate_tau` / `estimate_embedding_dim`** — automated Takens embedding parameter selection via TDMI first minimum and FNN criterion. `return_fractions=True` mode for diagnostic plots
- **`pairwise_jaccard_sparse`** — vectorized pairwise Jaccard similarity via sparse matmul. Accepts RecurrenceGraph objects directly; `trim_to_min=True` handles different-sized embeddings from per-neuron parameters
- **`population_recurrence_graph`** — combine per-neuron recurrence graphs via joint (AND threshold) or mean strategies
- **TimeSeries integration** — all recurrence functions available as cached methods on `TimeSeries` and `MultiTimeSeries`, with automatic tau/dim estimation and Theiler window calculation
- **Optional Numba acceleration** — JIT-compiled RQA scanning for large recurrence matrices

### INTENSE features

- **Signal ratio** — quantitative selectivity strength metric for binary and linear continuous features. Measures how much stronger the neural response is during active vs baseline periods (`b913762`, `b87d39d`)
- **Anti-selectivity filter** — `remove_anti_selective` option drops neurons with signal_ratio <= 1 before disentanglement, removing suppressed responses that confuse redundancy/synergy analysis (`ca68532`)
- **Disentanglement delay correction** — optimal delays now applied during CMI computation in the disentanglement pipeline, fixing a bias where unshifted features underestimated multi-feature interactions (`81cb05c`)
- **Exhaustive shuffle sampling** — when the number of valid circular shifts is small, INTENSE now samples exhaustively instead of drawing with replacement, eliminating duplicate shuffles (`20de17b`)

### INTENSE bug fixes

- **Circular feature `_2d` handling** — original circular features now correctly excluded from the feature bunch when their `_2d` (cos, sin) counterparts are present, preventing double-counting in significance testing (`2ec0299`)
- **2D copula axis bug** — `np.roll` axis corrected for 2D copula-normal data in the FFT path (`cef50be`)
- **Signal ratio delay alignment** — uses `np.roll` instead of array truncation, preserving frame count consistency (`c9ee988`)
- **Feature-feature pipeline return arity** — `compute_feat_feat_significance` now returns a consistent 5-tuple across all code paths (`c7f3ddb`)

### Dimensionality reduction

- **ClassificationLoss** — supervised loss component for autoencoders that trains embeddings to preserve categorical structure alongside reconstruction (`46e5a75`)
- **FlexibleVAE latent dimension** — `_latent_dim` now correctly passed during VAE construction (`f33b31b`)
- **Optimizer parameter deduplication** — duplicate parameter registration in autoencoder models fixed (`70426b9`)
- **Graph preprocessing** — explicit `None` for `graph_preprocessing` now respected instead of falling through to default (`ecd2e45`)

### Performance

- **FFT-accelerated TDMI** — `get_tdmi` uses FFT cross-correlation for GCMI estimator, matching the INTENSE pipeline optimization (`8a4848d`)
- **INTENSE pair masking** — FFT cache builder skips unused neuron-feature pairs when `pair_mask` is provided (`ca59fa8`)
- **Cell-cell memory** — float32/int32 casting for cell-cell significance arrays reduces peak memory by 50% (`bb2661c`)
- **ProximityGraph construction** — skip directionality detection, use cKDTree for neighbor search, vectorized sparse operations (`66a327a`, `6cd8823`)

### Tutorial notebook

- **Notebook 06: Recurrence analysis** — Colab-ready tutorial covering delay embedding, recurrence plots, RQA, three graph representations (RG, HVG, OPN), windowed regime detection, and population module recovery via Jaccard similarity network. Full ReadTheDocs API cross-links and metric explanations

### Documentation

- **Recurrence API reference** — 7 Sphinx pages covering all recurrence submodules (embedding, recurrence_graph, rqa, population, visibility, opn, plotting)
- **Notebook validation protocol** — added checks for API cross-links and user-friendly concept explanations
- **Example validation** — all 25 examples re-verified; output path fixes, ASCII compliance

---

## [1.0.0] - 2026-03-01

**First stable release**

95 commits, 282 files changed, 30,481 insertions, 9,826 deletions since v0.7.2.
1,875 tests passing on Linux, macOS, Windows (Python 3.9-3.13).

### INTENSE performance

- **FFT cache build 2x faster** — precompute per-signal FFT and std once (520 unique signals instead of 20,000 pairs for a 500-neuron × 20-feature problem), then combine via cross-correlation. Bit-exact results. (`9d865c3`)
- **Stage 2 scan 1.4x faster** — replaced `scipy.stats.rankdata` with count-based comparison, vectorized per-neuron cache lookup to eliminate Python inner loop. (`fe9bb55`)
- **FFT-accelerated `av` metric** — average-value selectivity metric now uses the FFT path, matching cc/pearson_cc performance. (`7e37c5b`)

### INTENSE features

- **Feature shuffle masks** — independent circular-shift exclusion zones for calcium (CA_SHIFT_N_TOFF=5 frames) and features (MIN_FEAT_SHIFT_SEC=2s), replacing the single global minimum shift. Prevents trivial self-correlation at small shifts without over-restricting the shuffle range. (`8744e52`)
- **`feature_types` parameter** — override auto-detected feature subtypes (e.g., force `head_direction` to `circular`, `trial_type` to `categorical`) in `load_exp_from_aligned_data`. (`98da360`)
- **Automatic circular → (cos, sin) encoding** — circular features are automatically transformed to 2D representations for MI estimators that assume Euclidean distance. Controlled by `create_circular_2d` parameter. (`aca9d69`)
- **`mi_estimator_kwargs` passthrough** — thread estimator-specific parameters (e.g., KSG neighbors, LNC alpha) through the entire INTENSE pipeline. (`9075eee`)
- **MTS delay optimization** — MultiTimeSeries features (e.g., 2D position) now support optimal delay search. (`2b0f9d4`)
- **Post-hoc pre_pval reconstruction** — reconstruct Stage 1 p-values from saved shuffle data without re-running the analysis. (`7a6b6e4`)

### INTENSE refactoring

- **`intense_base.py` factored into 4 modules** — extracted validation (`intense_validation.py`), FFT cache management (`fft.py`), multiple-comparison correction (`corrections.py`), and delay optimization (`delay.py`). The monolithic file is now the orchestrator only. (`c5f5d59`, `b45cd1b`)
- **Removed deprecated parameters** — `joint_distr` (use `find_joint=True` instead) and `allow_mixed_dimensions` (MTS delay optimization makes this unnecessary). Clean deprecation with no silent fallbacks. (`afe68f2`, `f60e488`)

### Experiment & data loading

- **`Experiment.add_feature()`** — register dynamic features after initialization with full attribute binding, shuffle mask application, and hash rebuild. Fixes disentanglement invisibility when features are added via dict assignment. (`520bc27`)
- **3D place cell support** — volumetric spatial manifold generator for 3-photon and light-sheet experiments. (`8842516`)
- **Experiment partitioning** — split experiments by time windows or trial indices for cross-validation. (`3f44f77`)
- **Circular feature rescaling** — detects and rescales [0,1]-normalized circular features to [0, 2π] before INTENSE analysis, preventing silent MI underestimation. (`7edf26e`)

### Tutorial notebooks (new)

Six Colab-ready notebooks with auto-generation scripts (`tools/create_notebook_0X.py`):

0. **DRIADA overview** — Core data structures, quick tour of INTENSE, dimensionality reduction, and networks (`0f9b806`)
1. **Data loading & neuron analysis** — Experiment construction, spike reconstruction methods comparison, surrogate generation (`37b71d4`)
2. **Selectivity detection with INTENSE** — Two-stage testing, MultiTimeSeries features, circular features, multiple comparison correction (`38fa6c4`)
3. **Population geometry & DR** — MVData API, method comparison benchmark (PCA, Isomap, UMAP), sequential DR, autoencoder DR, circular manifold extraction, INTENSE-guided DR (`df27aef`)
4. **Network analysis** — Network construction, spectral decomposition, community detection, thermodynamic entropy, ProximityGraph from DR (`e1515fc`)
5. **Advanced capabilities** — INTENSE + DR pipeline, leave-one-out importance, RSA, RNN analysis (`b4d2b15`)

All notebooks verified executable via `tools/verify_notebooks.py`. Cross-navigation links and API documentation links. Sentence case throughout.

### Documentation overhaul

- **28 docstring-signature mismatches fixed** — parameter names, types, and counts verified against source across all public functions. (`ce1065c`)
- **All Sphinx cross-references fixed** — broken `:func:`, `:class:`, `:meth:` references and non-clickable See Also entries corrected. (`c5d6112`, `a05c655`)
- **Quickstart rewritten** — removed references to deleted functions, fixed undefined variables in code examples. (`09dcbcb`)
- **README rewrite** — added data requirements section, pipeline examples, Colab badges, macOS CI badge, synced citation sections. (`5244ec3`, `33b98fd`, `235874f`)
- **Network-DR relationship documented** — ProximityGraph inherits from Network; documented in module docstrings, Sphinx RST, and notebook 03/04 cross-references. (`c6f5fd8`, `b223d3e`, `7f89c8b`, `c18193b`)
- **INTENSE math framework** — added FFT-accelerated permutation testing explanation to docs. (`34c25dc`)

### Test quality

- **36 RED findings resolved** — zero-assertion tests, loose tolerances for exact results, dead code, and lowered-bar comments identified by `tools/validate_tests.py` and fixed. (`add6f37`, `c57e700`, `cec65cd`)
- **Flaky CI tests fixed** — RSA cache division by zero, diffusion maps threshold too tight for cross-platform variance, JIT benchmark timing resolution on Windows, warmup fixture durations too short for shuffle mask exclusion zones. (`aefcc22`, `4d46560`, `e70353c`)
- **Python 3.13 CI** — added to test matrix. (`4aa1b36`)

### Bug fixes

- **Shift index out-of-bounds after downsampling** — invalid-shift indices could exceed array length when `ds > 1`; now clipped. (`6aeeff7`)
- **Ground truth `_2d` names** — synthetic generator `expected_pairs` now use `_2d` suffixed names for circular features, matching the auto-created 2D representations. (`a9ee6ef`)
- **t-SNE/UMAP parameter forwarding** — `perplexity` and `random_state` were silently swallowed by `**kwargs`; now properly forwarded. (`28533cd`)
- **IntenseResults JSON round-trip** — dict keys converted from int to string during serialization; now handled correctly on load. (`04b7690`)
- **NumPy scalar compatibility** — `ca_mse_error` returned ndarray instead of scalar on newer NumPy; extracted with `.item()`. (`eebcc0a`)
- **Network.n_cc guard** — connected components count now handles uninitialized graph state. (`28533cd`)
- **Bare except narrowed** — `neuron.py:2826` catch-all replaced with `except (ValueError, TypeError)`. (`4aa1b36`)
- **Gamma-ZI fit warning** — silent `p=1.0` fallback on MLE failure now emits `RuntimeWarning`. (`4aa1b36`)
- **Windows encoding** — emoji in doc tool output replaced with ASCII; em dash bytes in RST fixed. (`f20fed4`, `e70353c`)

### Code quality & refactoring

- **FFT module reorganization** — `info_fft.py` (1,130 lines) and `info_fft_utils.py` (256 lines) extracted from `info_base.py`. `rfft`/`irfft` replacing `fft`/`ifft` for 50% speedup. 100-1000x memory reduction in MTS functions. Shared helpers eliminate ~40% code duplication. All public APIs preserved via re-exports. (`info_base.py` reduced from 3,246 to 2,311 lines)
- **Neuron module reorganization** — `neuron.py` (3,807 lines) factored into `calcium_kinetics.py`, `signal_preprocessing.py`, `event_detection.py`. Backward compatible via static method delegation.
- **Black + isort** applied across entire codebase (177 files)
- **Removed MDS and t-SNE from notebook 03** — too slow for educational use; replaced with Laplacian Eigenmaps in visualization. (`fa43796`)
- **`visualize_circular_manifold` exported** from public API. (`28533cd`)

### Tooling

- **`tools/verify_notebooks.py`** — executes all notebook code cells against current API, catching broken examples before release. (`fa43796`)
- **INTENSE validation benchmark** — SNR × skip_prob parameter sweep across 315 configurations comparing GCMI vs Pearson methods. (`ef00bc2`, `844905f`)
- **`tools/validate_tests.py`** — automated test quality checker flagging zero-assertion tests, loose tolerances, and dead code. (`add6f37`)

### Project governance (new)

- Academic paper (`paper.md`) with literature review covering NIT, MINT, FRITES, CaImAn, Suite2p, CEBRA
- Bibliography (`paper.bib`) with 38 references
- Publications list (`PUBLICATIONS.md`) — 8 research papers using DRIADA
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff`, `AUTHORS.yaml`
- PR template (`.github/pull_request_template.md`)

---

## [0.7.2] - 2026-01-21

**🔧 Batch processing CLI and disentanglement analysis enhancements**

### Performance
- **Discrete-Discrete FFT Vectorization** - 50-100x speedup for `mi_dd_fft` computation via vectorized operations
- **FFT Memory Optimization** - Up to 200x memory reduction in FFT modules through improved buffer management
- **MI Value Caching** - Pre-computed MI values cached in FFT cache for 4-5x speedup in repeated lookups
- **Disentanglement Parallelization** - MI lookup tables and parallel FFT cache; parallelized per-neuron processing
- **IPC Overhead Reduction** - Split `fft_cache` per worker to reduce inter-process communication in parallel jobs
- **Feature Copula Pre-computation** - Pre-compute copula cache before parallel loop to avoid redundant computation
- **Calcium Signal Vectorization** - Vectorized convolution for spike-to-calcium signal reconstruction

### Features
- **Batch Processing CLI**
  - `--dir` option for processing multiple experiment files in a directory
  - `--skip-computed` flag to resume interrupted batch runs, loading existing stats from CSV
  - `--parallel-backend` option with global `PARALLEL_BACKEND` config (loky, threading, multiprocessing)
  - Backend-specific parallel config with `pre_dispatch` tuning for memory control
  - Timeout wrapper for autonomous batch processing using `subprocess.Popen` polling
  - Incremental batch summary saving after each file (fault tolerance)
  - Automatic cache clearing for memory management in long-running jobs
  - Upgraded to joblib 1.5.0 with `idle_worker_timeout` for worker cleanup

- **Disentanglement Analysis**
  - Composable pre-filters for disentanglement analysis (spatial, temporal, threshold-based)
  - Filter examples added to `run_intense_analysis` script
  - Disentangled stats and significance output tables for publication-ready results

- **I/O & Data Loading**
  - New INTENSE I/O module using NPZ format (removes HDF5 dependency)
  - Tool for loading synchronized experiment `.npz` files
  - Experiment configs for `selectivity_dynamics` package

- **Profiling**
  - Internal timing profiling for INTENSE pipelines
  - Timing instrumentation for FFT cache building

### Fixed
- **Windows Process Handling** - Changed joblib backend to `loky` to prevent CMD hanging; use `Popen` polling to prevent timeout wrapper freeze
- **Memory Leaks** - Added `gc.collect()` after each experiment to prevent memory accumulation in batch processing
- **Zero Column Errors** - Use `aggregate_multiple_ts` in exp_build to add noise and avoid degenerate feature matrices
- **Disentanglement Robustness** - Improved numerical stability with spatial filter fallbacks
- **Google API Warning** - Suppressed spurious authentication warning
- **Test Stability** - Relaxed flaky test tolerances for CI reliability

### Changed
- Consolidated IABS filename parsing into `driada.utils.naming` module
- Removed HDF5 dependency from INTENSE results (replaced with NPZ format)

---

## [0.7.1] - 2026-01-17

**🚀 Enhanced performance and data loading capabilities**

### Performance
- **MTS-MTS FFT Acceleration** - 3-200x speedup for mutual information computation between MultiTimeSeries pairs (d1+d2 ≤ 6). Uses FFT-based cross-covariance computation with block determinant formula via Schur complement. Enables efficient analysis of multivariate neural dynamics (e.g., 2D position vs 2D neural trajectory). Complexity: O(d₁ × d₂ × n log n + nsh × d³).

- **Memory Optimization for INTENSE** - New `store_random_shifts` parameter (default: False) reduces memory usage by ~400MB for typical datasets (N=500 neurons, M=20 features, nsh=10,000). Random shift indices are not persisted unless explicitly requested, while preserving all MI values for analysis. Added `memory_usage()` method to `IntenseResults` for diagnostics.

### Features
- **Experiment Building Enhancements**
  - `aggregate_features` parameter in `load_exp_from_aligned_data()` enables combining multiple 1D features into MultiTimeSeries before building Experiment objects (e.g., `{('x', 'y'): 'position'}`)
  - Reserved key filtering prevents neural data keys (`calcium`, `spikes`, `sp`, `asp`, `reconstructions`) and metadata (`_metadata`, `_sync_info`) from being treated as behavioral features
  - Improves workflow for analyzing relationships between position/velocity and neural activity

### Fixed
- **Critical FFT Conjugation Bug** - Fixed incorrect FFT cross-correlation direction in `compute_mi_mts_mts_fft` that caused wrong MI values at non-zero shifts. Discovered during comprehensive verification testing. Changed from `conj(fft_x1) * fft_x2` to `fft_x1 * conj(fft_x2)` to correctly match `np.roll` semantics.
- **Documentation** - Removed invalid cross-references for missing functions and user guide sections
- **Test Stability** - Fixed flaky CI tests by adding proper imports, fixed random seeds, and increased connectivity parameters in manifold tests

### Added
- Comprehensive test suite for MTS-MTS FFT (27 unit tests + 3 integration tests) verifying correctness at all shifts with rtol=1e-7
- Benchmark script (`tools/benchmark_mts_mts_fft.py`) demonstrating speedup characteristics across different parameter regimes (n=1,000 to n=60,000, nsh=100 to nsh=10,000)

---

## [0.7.0] - 2026-01-13

**🚀 Major performance and stability release**

### Performance
- **FFT Acceleration for INTENSE** - 10-100x speedup through FFT-based mutual information computation across shuffle loops, delay calculation, and discrete-continuous MI operations. Unified FFT pipeline with intelligent caching.

### Critical Fixes
- **Cache Collision Bug** - Fixed critical bug where all neurons returned identical MI values due to generic TimeSeries naming causing FFT cache collisions. Implemented comprehensive naming strategy ensuring unique cache keys.

### Added
- **Zero-Inflated Gamma (ZIG)** distribution for improved MI null hypothesis testing
- **Tuned Selectivity Generator** with disentanglement analysis metrics for INTENSE pipeline
- **Configurable Random Seeds** for graph construction ensuring reproducible manifold learning experiments
- **Publication Framework Enhancements** - Extended `StylePreset` with sizing parameters and accessor methods

### Changed
- **Synthetic Data Module** - Consolidated all generators into unified `generators.py` with standardized signatures, explicit kwargs, and improved reproducibility
- **Examples Updated** - Validated and improved 10+ examples including complete RSA rewrite using tuned selectivity generator, enhanced Network Analysis with spectral properties, and updates across INTENSE, dimensionality reduction, and manifold examples
- **Code Quality** - Applied Black formatter (line-length 100) across codebase

### Statistics
- 215 files changed, 20,762 insertions, 14,960 deletions
- 41 new tests added (FFT cache, multicomp correction, MTS FFT)
- Test coverage: `intense_base` 81.85%, `info_base` 88.48%
- All 1,681 tests passing

---

## [0.6.6] - 2025-12-01

### Added
- **Dependency Management**
  - Lazy torch imports with conditional GPU support for wavelet detection
  - Reduces import overhead and enables CPU-only environments without requiring PyTorch installation
  - GPU toggle allows users to control whether torch-based wavelet detection uses CUDA acceleration

### Changed
- **Distribution Optimization**
  - Excluded images and data files from PyPI distribution package
  - Reduced tarball size to <1 MB (was >10 MB with example data)

### Fixed
- **Test Stability**
  - Increased shuffle iterations to 1000 for 2D manifold tests (previously failed intermittently with default 100 shuffles)
  - Ensures consistent statistical power in null hypothesis testing

---

## [0.6.5] - 2025-12-01

### Added
- **Wavelet Optimization**
  - Batch optimization mode for wavelet-based event detection
  - Vectorized processing of multiple neurons simultaneously (10-50× speedup for large datasets)
  - New reconstruction workflow balancing accuracy and computational efficiency

### Fixed
- **Dimensionality Reduction**
  - Relaxed diffusion maps variance test to check total variance preservation trend
  - Previously failed due to strict per-eigenvalue thresholds; now validates overall manifold structure

### Changed
- Resolved merge conflicts from parallel feature development branches

---

## [0.6.4] - 2025-11-01

### Added
- **Publication Tools**
  - Multi-panel figure framework for generating journal-quality visualizations
  - Precise physical sizing control (inches/cm) for manuscript submissions
  - Customizable subplot layouts and spacing

- **Testing**
  - Comprehensive test suites for quantum metrics, manifold analysis, wavelet detection, and neuron quality assessment
  - Improved coverage for edge cases in signal processing

### Changed
- **Spike Reconstruction**
  - Major refactor introducing iterative threshold detection algorithm
  - Alternates between threshold estimation and spike extraction until convergence
  - Balances sensitivity (detecting weak events) and specificity (avoiding false positives)

### Fixed
- **Statistical Testing**
  - Eliminated spurious correlations in INTENSE null hypothesis test
  - Proper surrogate generation now preserves temporal autocorrelation structure
  - Ensures accurate Type I error control during Holm-Bonferroni correction

- **Event Detection**
  - Unified SNR calculation between wavelet and threshold methods (previously reported inconsistent quality metrics)
  - Metrics (amplitude, correlation, SNR) now compatible with both detection approaches
  - Threshold computation uses original signal instead of residuals (prevents threshold drift during iteration)

- **Kinetics Optimization**
  - Fixed silent failures for signals with long decay time constants (t_off > 200 frames)
  - Added safety checks capping kernel length at 2000 frames
  - Warns users about suspicious t_off values incompatible with typical calcium indicators

### Improved
- Test tolerance relaxation for numerical edge cases
- .gitignore specificity for development artifacts

---

## [0.6.1] - 2025-10-01

### Added
- **Frame Rate Adaptivity**
  - Complete FPS (frames per second) adaptivity implementation
  - Automatic time constant conversion for varying imaging frequencies
  - Handles datasets from 5 Hz (slow volumetric) to 100+ Hz (fast planar) imaging

- **Development Environment**
  - Conda environment specification (`environment.yml`) for reproducible setup
  - Pins exact versions of scientific Python stack (numpy, scipy, scikit-learn, etc.)

### Fixed
- **Kinetics Optimization**
  - Event regions now preserved during rise/decay time constant fitting
  - Previously could lose detected calcium transients when re-optimizing parameters
  - Added regression tests to prevent future breakage

### Changed
- Added Neuron class usage example demonstrating end-to-end calcium imaging workflow
- Cleaned up accidentally committed debug and analysis artifacts

---

## [0.6.0] - 2025-09-01

### Added
- **Kinetics Analysis System**
  - Automated optimization of calcium indicator rise/decay time constants (τ_rise, τ_off)
  - Fits double-exponential kernel to observed calcium dynamics
  - Uses RMSE minimization between observed and reconstructed calcium traces

- **Event Quality Metrics**
  - Amplitude extraction from wavelet coefficients and threshold crossings
  - SNR (Signal-to-Noise Ratio) calculation for transient quality assessment
  - Template correlation metrics for validating event shape consistency
  - Deconvolution support for spike inference from calcium traces

### Fixed
- **Critical Reconstruction Bugs**
  - Amplitude extraction from wavelet coefficients (was systematically underestimating event strength)
  - SNR interface unification across wavelet and threshold detection methods
  - Kinetics parameter propagation through reconstruction pipeline

### Changed
- Completed major code quality fixes preparing for public pre-release
- Unified SNR calculation interface

---

## [0.5.1] - 2025-08-01

### Added
- **Cross-Validation Framework**
  - Leave-one-out (LOO) dimensionality reduction analysis
  - Validates manifold structure stability when systematically excluding neurons
  - Integration with INTENSE for selectivity-guided validation

- **Visualization Enhancements**
  - `make_beautiful()` function for publication-quality plot styling
  - Customizable legend positioning (upper/lower × left/right, outside options)
  - Improved default aesthetics (font sizes, line widths, color schemes)

- **Data Management**
  - Google Drive share link support for collaborative data sharing
  - `router_source` parameter in experiment loading for flexible data backends
  - Support for multiple simultaneous data sources in IABS router

- **Analysis Features**
  - Downsampling support for LOO analysis on large datasets (reduces computation 10-100×)
  - Embedding visualization with automatic dimension detection

### Fixed
- Quality metrics validation for calcium imaging pipelines
- Test suite stability improvements

---

## [0.4.0] - 2025-07-01

### Added
- **CI/CD Infrastructure**
  - GitHub Actions workflows for automated testing
  - Codecov integration for coverage tracking
  - Test coverage requirements: 80%+ for merging to main branch

- **Comprehensive Testing**
  - Coverage sprint achieving 80%+ across all major modules:
    - `information/`: 88.7% (INTENSE, GCMI, entropy functions)
    - `dim_reduction/`: 87.3% (PCA, Isomap, UMAP, Diffusion Maps)
    - `network/`: 96.2% (graph construction, topology metrics)
    - `experiment/`: extensive exp_base.py and neuron.py tests
  - Import tests ensuring all modules load without errors
  - Edge case handling for numerical stability

- **Dimensionality Reduction**
  - **Diffusion Maps**: complete eigen-decomposition implementation with heat kernel affinities
  - **Intrinsic dimension estimation**: correlation dimension, k-NN fractal dimension
  - **Graph preprocessing**: automatic defaults (e.g., UMAP requires connected graph, Isomap handles disconnected)
  - **API modernization**: `dr_sequence()` replacing legacy `dr_series` with better error messages

- **Information Theory**
  - **KSG estimator**: Kraskov-Stögbauer-Grassberger k-NN mutual information as alternative to GCMI
  - **Estimator selection**: `mi_estimator` parameter in INTENSE pipelines ('gcmi' or 'ksg')
  - **Automatic LNC**: local non-uniformity correction alpha selection for KSG
  - **JIT optimization**: Numba compilation for GCMI functions (10-100× speedup for large datasets)

- **Network Analysis**
  - **Gromov hyperbolicity**: curvature calculation for network geometry
  - **Partial directions**: construct graphs using subset of features
  - **Topology metrics**: clustering coefficient, path lengths, community structure

- **Neural Network Models**
  - **Flexible autoencoders**: modular loss composition system
  - **Loss functions**: reconstruction MSE, orthogonality penalties, correlation losses
  - **Architecture options**: skip connections, batch normalization, dropout
  - **Time series support**: advanced type detection for temporal vs. static data

### Changed
- **API Improvements**
  - Dimensionality reduction functions accept `verbose` parameter (suppresses progress print statements)
  - Matrix utilities automatically branch between dense numpy and sparse scipy implementations
  - Simplified parameter passing with better validation

- **RSA Module**
  - Major refactoring improving code clarity
  - Better integration with dimensionality reduction workflows
  - Simplified correlation distance calculations

### Fixed
- **Critical Bugs**
  - Manifold metric numerical stability (eliminated NaN propagation)
  - ProximityGraph edge weight doubling in k-NN construction (was creating 2× heavier graphs)
  - Lost nodes calculation in graph giant component extraction
  - Zero columns in discrete attribute handling (now raises informative error)

- **Precision Issues**
  - Floating-point formatting in axis labels and tick marks
  - Matrix condition number checks before inversion

### Removed
- **Deprecated code**
  - `signals` module (functionality migrated to utils)
  - Legacy `dr_series` function (use `dr_sequence` instead)

---

## [0.2.0] - 2025-03-01

### Added
- **Synthetic Data Generators**
  - **Mixed selectivity populations**: neurons responding to multiple task variables with ground truth
  - **3D spatial manifolds**: volumetric place cell populations for navigation studies
  - **2D spatial manifolds**: planar place fields with adjustable coverage and overlap
  - **Circular manifolds**: head direction cells with von Mises tuning curves
  - **Validation framework**: compare dimensionality reduction against known ground truth geometry

- **Dimensionality Estimation**
  - **Linear methods**:
    - PCA-based effective dimension (proportion of variance threshold)
    - Effective rank (entropy of eigenvalue distribution)
  - **Nonlinear methods**:
    - k-NN fractal dimension (scales with neighbor distance)
    - Correlation dimension (box-counting on embedding)
  - **Circular extraction**: identify ring-like manifolds from population activity

- **Documentation**
  - Interactive Jupyter notebooks demonstrating end-to-end workflows
  - README overhaul explaining DRIADA's vision: bridging single-neuron selectivity and population dynamics
  - Example gallery with 15+ analysis pipelines

### Changed
- **Project Scope**
  - Unified framework integrating INTENSE (single-neuron selectivity) with dimensionality reduction (population structure)
  - Renamed internal documentation from `_intense_backlog.md` to `_backlog.md` reflecting broader mission

### Fixed
- 3D spatial manifold generation stability (optimized firing rate parameters)
- Test numerical tolerance for nonlinear dimension estimators

---

## [0.1.x] - 2024-2025

**Initial development releases establishing core functionality**

### INTENSE Module (Information-Theoretic Evaluation of Neuronal Selectivity)

#### Statistical Framework
- **Gaussian Copula Mutual Information (GCMI)**: continuous estimator handling arbitrary distributions
- **Two-stage testing**:
  - Stage 1: rank-based non-parametric test (fast, conservative)
  - Stage 2: parametric gamma distribution fitting (precise p-values for significant relationships)
- **Multiple comparison correction**: Holm-Bonferroni controlling family-wise error rate
- **Optimal shift search**: detect delayed relationships (e.g., sensory → motor lag)
- **Mixed selectivity disentanglement**: separate unique vs. shared information using interaction information

#### Analysis Workflows
- Cell-cell interaction information (synergy, redundancy)
- Feature-feature joint encoding
- Single-cell selectivity for behavioral variables
- Parallel processing for large-scale multi-neuron recordings

### Dimensionality Reduction Framework

#### Classical Methods
- **PCA**: principal component analysis with variance-based selection
- **Factor Analysis**: probabilistic latent variable model with noise modeling

#### Manifold Learning
- **Isomap**: geodesic distance preservation via graph shortest paths
- **UMAP**: uniform manifold approximation with fuzzy topology
- **t-SNE**: t-distributed stochastic neighbor embedding for visualization
- **Diffusion Maps**: spectral embedding based on random walk diffusion

#### Graph Construction
- Heat kernel affinities with adaptive bandwidth
- k-NN and ε-ball proximity graphs
- Giant component extraction for disconnected graphs
- Configurable distance metrics (Euclidean, correlation, etc.)

### Calcium Imaging Pipeline

#### Event Detection
- **Wavelet-based**: multi-scale decomposition with adaptive thresholding
- **Threshold-based**: iterative baseline-crossing detection
- **Quality metrics**: amplitude, SNR, shape correlation

#### Signal Reconstruction
- Double-exponential kernel convolution (rise + decay dynamics)
- Spike-to-calcium forward model
- Parameter optimization for indicator kinetics

### Experiment Framework

#### Data Management
- **Unified container**: neural activity + behavioral variables + metadata
- **Multi-cell support**: analyze 10-1000+ neurons simultaneously
- **HDF5 serialization**: efficient storage for large datasets (>1 GB recordings)
- **Flexible loading**: support for various acquisition systems (Inscopix, Miniscope, 2-photon)

#### Integration
- Seamless INTENSE → DR pipeline: map selectivity onto population manifolds
- Synthetic data validation: test pipelines on ground truth before real data

### Infrastructure

#### Development
- Python package structure (setuptools/pip installable)
- Modular architecture: independent modules for information theory, DR, experiment handling
- Public API via `__init__.py` exports

#### Testing
- pytest framework with fixtures
- Unit tests for mathematical functions
- Integration tests for full workflows
- Doctests in function docstrings

#### Documentation
- Sphinx-based HTML documentation
- NumPy-style docstrings
- Examples embedded in docstrings
- Reference API documentation

---

