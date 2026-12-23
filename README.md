# Numerical experiments: Asymptotic Optimality in Data-Driven Decision Making

This repository contains the code and the stored results behind Section 5 (numerical experiments) and the
corresponding appendix of

> Anonymous authors. *Asymptotic Optimality in Data-Driven Decision Making.* (under review)

Every figure and table of Section 5 can be redrawn from the stored results in a few seconds, without rerunning
any experiment. The experiments themselves can be rerun from scratch; with the fixed seeds they reproduce the
stored results.

## Requirements

Python 3.11 with numpy, scipy and matplotlib (versions used: see `requirements.txt`):

```
pip install -r requirements.txt
```

All scripts are run from the repository root, e.g. `python paper_figures.py`, or with the Run button of VS Code
when the repository folder is opened as the workspace.

## Reproducing the figures and tables of the paper

| script | output | in the paper |
|---|---|---|
| `paper_figures.py` | `paper_figures/fig_gap_beta.pdf` | Figure `fig_plot_newsvendor_GapBeta` |
| | `paper_figures/fig_E4_sensitivity.pdf` | Figure `fig_plot_sensitivity` |
| | `paper_figures/fig_E1_scaling.pdf` | Figure `fig_plot_newsvendor_average_regrets` |
| | `paper_figures/fig_E2_d50.pdf` | Figure `fig_plot_robust_newsvendor` |
| | `paper_figures/fig_E6_gauss.pdf` | Figure `fig_plot_gauss` |
| `paper_tables.py` | `paper_tables/table_finite_n.tex` | Table `tab_finite_n` |
| | `paper_tables/table_E3b_modelclass.tex` | Table `tab_modelclass` |
| | `paper_tables/table_E7_gauss_shift_extended.tex` | Table `tab_gauss_shift` |
| | `paper_tables/table_E2.tex` | Table `tab_E2_limits` (appendix) |

Both scripts only read the stored results; no solver is called and no random number is drawn.
`paper_figures/all_figures.pdf` collects all figures for a quick check.

## Rerunning the experiments

| script | experiments | stored results | run time (laptop, one core) |
|---|---|---|---|
| `nv_experiments.py` | all newsvendor experiments (list below) | `results/*.npy`, `results/log.txt` | about 6 days in total |
| `nv_modelclass_tables.py` | restricted model class (E3b) | `results_E3b/` | seconds |
| `nv_gauss.py` | Gaussian two-asset portfolio (E6) | `gauss_results/` | about 10 min |
| `nv_gauss_shift.py` | Gaussian portfolio with a biased source (E7) | `gauss_shift_results/` | about 3 min |

`nv_experiments.py` is checkpointed and can be interrupted. Options:
`--list` (experiments and their run times), `--only E4_d8,FN` (selected experiments),
`--test` (tiny sizes into `results_test/`, a code check of about 10 min).
An existing result file is not recomputed; delete it to rerun the experiment.

Experiments of `nv_experiments.py`:

| name | content | used in |
|---|---|---|
| `E4_d8`, `E4_d50` | consistency gap and sensitivity in $(\beta, r)$ | `fig_gap_beta`, `fig_E4_sensitivity` |
| `E1` | regret as a function of $n$ for $d \in \{8, 50, 200\}$ | `fig_E1_scaling` |
| `FN` | finite-sample rule | `table_finite_n` |
| `E2_d8`, `E2_d50` | robust newsvendor, heterogeneous sources, finite $n$ | `fig_E2_d50`, `table_E2` |
| `E2L_d8`, `E2L_d50` | the same in the limit $n = \infty$ | `table_E2` |
| `ACC` | accuracy of the reduced solver settings used at $d = 50$ | appendix (text) |
| `VX` | whether the vertex sources are the least favorable sources ($d = 8$) | supporting check, not in the paper |
| `RT` | run time per decision | not in the paper |
| `E3` | first design of the restricted-model-class experiment | not in the paper; the paper reports E3b |

`nv_figures.py` writes draft figures (`Images/`), draft tables and `results/report_numbers.txt`, which lists the
numbers quoted in the text of Section 5 with their standard errors. The figures and tables of the paper are those
of `paper_figures.py` and `paper_tables.py`.

## Checks

| script | what it checks | output |
|---|---|---|
| `test_solvers.py` | every batched solver of `nv_core.py` against brute-force scipy optimization (small $d$) | console |
| `checks/check_plugin_radius.py` | robust plug-in: radius $10^{-9}$ (as computed) against radius exactly $0$ | `checks/results/check_plugin_radius.txt` |
| `checks/check_grid_reduced_settings.py` | robust regret rules at $d = 50$: reduced settings and competitor on the grid against full settings with refinement | `checks/results/check_grid_reduced_settings.txt` |

The last two are the checks reported in the appendix. Both accept `--quick` for a short code check.

## Code

- `nv_core.py`: the newsvendor model and all solvers (worst cases, decision rules); every worst case is reduced to
  scalar root finding or golden-section search, vectorized over sample paths.
- `nv_experiments.py`: configuration (rate, penalty, grids, sample sizes, seeds) and all newsvendor experiments.
  Its header lists the principles of the experiments (common random numbers for all rules, parameters fixed in
  advance, exact evaluation of the regret).

## Notation

The code follows the paper: $r$ is the rate, $\ell_{\alpha,\beta}^{-1}(y) = (e^{\beta y} - 1)/\beta + \alpha y$ the
inverse penalty (default $\alpha = \beta = 1$, $r = 0.1$), $R = 0.2$ the contamination radius of the robust
newsvendor, and regrets are evaluated exactly at the nominal law.
