# Sparse Identification of Nonlinear Dynamics

This directory contains an implementation of *Sparse Identification of Nonlinear Dynamics* for [CTF-for-Science](https://github.com/CTF-for-Science).

Sparse Identification of Nonlinear Dynamics (SINDy)* [1] is an algorithm designed to identify nonlinear dynamical systems $\dfrac{d}{dt}𝙭(t) = 𝙛(𝙭(t))$ from time-series data. Sparsity promoting strategies are considered in order to obtain interpretable dynamical systems with few active terms in the governing equations, capable of accurately extrapolating beyond training data. Specifically, given the matrices $X$ and $\frac{d}{dt} X$ collecting, respectively, the time-series $X_{i,j} = x_i(t_j)$ and $\frac{d}{dt} X_{i,j} = \frac{d}{dt}x_i(t_j)$ for $i=1,...,n$ and $j = 1,...,m$, the dynamical system $\dfrac{d}{dt}𝙭(t) = 𝙛(𝙭(t))$ is approximated through

$$
\dfrac{d}{dt} X = \Theta(X) \Xi
$$

where $\Theta(X)$ is a library of regressions terms (polynomials or trigonometric functions are typically considered) and $\Xi$ are the corresponding coefficients, which are determiend through linear regression. To promote sparsity, the Least Absolute Shrinkage and Selection Operator (LASSO) or Sequentially Thresholded Least SQuares (STLSQ) are typically considered to determine the coefficient values.

<br />
<p align="center" width="65%">
  <img width=100% src="./sindy.png" >
  <br />
</p>
<br />

## Files
- `sindy.py`: Contains the `SINDy` class implementing the model logic based on [pysindy](https://github.com/dynamicslab/pysindy).
- `run.py`: Batch runner script for running the model across multiple sub-datasets in the [CTF-for-Science](https://github.com/CTF-for-Science) framework.
- `run_opt.py`: Batch runner script for running the model across multiple sub-datasets with hyperparameter tuning in the [CTF-for-Science](https://github.com/CTF-for-Science) framework.
- `optimize_parameters.py`: Script for tuning the model hyperparameters
- `config/config_Lorenz.yaml`: Configuration file for running the model on the `Lorenz` test cases for all sub-datasets.
- `config/config_KS.yaml`: Configuration file for running the model on the `Kuramoto-Sivashinsky` test cases for all sub-datasets.
- `config/optimal_config_Lorenz_*.yaml`: Configuration file for running the model on the `Lorenz` test cases with optimal hyperparameters for every sub-datasets.
- `config/optimal_config_KS_*.yaml`: Configuration file for running the model on the `Kuramoto-Sivashinsky` test cases with optimal hyperparameters for every sub-datasets.
- `tuning_config/config_Lorenz_*.yaml`: Configuration file for tuning the model hyperparameters on the `Lorenz` test cases for every sub-datasets.
- `tuning_config/config_KS_*.yaml`: Configuration file for tuning the model hyperparameters on the `Kuramoto-Sivashinsky` test cases for every sub-datasets.
 
The configuration files in the `config` folder specify the hyperparameters for running the model with the following structure
```yaml
dataset:
  name: <dataset_name>  # Test case (e.g. PDE_KS, ODE_Lorenz)
  pair_id: <pair_id>    # Which sub-datasets to consider (e.g. [1, 2, 3], 'all')
model:
  name: SINDy
  POD_modes: <number_POD_modes>                                    # Number of POD modes for dimensionality reduction
  differentiation_method: <differentiation_method>                 # Differentiation method to employ
  differentiation_method_order: <differentiation_method_order>     # Order of the differentiation method
  feature_library: <feature_library>                               # Library functions to consider
  feature_library_order: <feature_library_order>                   # Order of the library functions
  optimizer: <optimizer>                                           # Optimizer to employ to fit the coefficients
  threshold: <threshold>                                           # Threshold value to sparsify the coefficients in the optimizer
  alpha: <alpha>                                                   # Regularization parameter in the optimizer
```

The configuration files in the `tuning_config` folder specify, instead, the possible hyperparameter values to explore while tuning them. 

## Usage

In the [CTF-for-Science](https://github.com/CTF-for-Science) framework, the SINDy model can be tested with the command

```bash
python models/sindy/run.py models/sindy/config_*.yaml
```

## Dependencies
- numpy
- pysindy

[pysindy]([https://github.com/lululxvi/deepxde](https://github.com/dynamicslab/pysindy)) can be installed through the following command
```bash
pip install pysindy
```

## References
[1] S.L. Brunton, J.L. Proctor, J.N. Kutz, *Discovering Governing Equations from Data by Sparse Identification of Nonlinear Dynamical Systems*. Proceedings of the National Academy of Sciences 113 (15): 3932–37 (2016). [https://doi.org/10.1073/pnas.1517384113](https://doi.org/10.1073/pnas.1517384113)

## Buildings dataset (SINDYc)

For `buildings`, `run.py` and `run_opt.py` use the `SINDYc` class in `sindyc.py`. Each task has a separate fit.
Zero-shot learns one sparse equation from up to 24,000 deterministically sampled derivative rows across intact
source series. Few-shot learns an equation for each target from its October–December data. The Buildings environment
needs NumPy and Numba.

- **Library:** all monomials up to `degree` (1 or 2) of the indoor temperature, solar radiation, outdoor
  temperature, `u`, and the last change (one step) of each. `n_changes` (default 1) adds older changes, as linear
  terms only: with their products, degree 2 would give over 1,000 terms. The changes stand in for the hidden thermal
  mass: indoor temperature jumps within one step when `u` changes and then drifts slowly.
- **Target:** the rate of change of indoor temperature over one step; the model is rolled out recursively.
- **Threshold:** applied to standardised coefficients (standard deviations of the rate per standard deviation of the
  term), so it means the same for every building. The constant term is never removed.
- **Ridge:** `ridge` (default 0.01) is added to the diagonal of the correlation matrix. Under PI control `u`
  follows the indoor temperature, and without a ridge some buildings get an unstable model.
- **Divergence:** the state is clipped at every step to its fit's training temperature range widened by 20 K.
  `n_clipped` counts clipped steps.
- **Inputs:** the rate over `[t, t+1]` uses the inputs at `t`, at both horizons.
- **Tuning:** random search with at most 100 trials and 4 h: `degree` 1 or 2, `threshold` log-uniform from 1e-5 to
  1e-1, `n_changes` from {1, 2, 4, 8, 16, 32}, `ridge` log-uniform from 1e-7 to 1e-1.

```bash
sbatch setup_env.sh                                # environment in ./.venv (requirements_buildings.txt)
# the following run inside a Slurm job, from this folder
.venv/bin/python -m pytest test_sindyc.py
.venv/bin/python run.py config/config_buildings_fs_PI_h96.yaml --split validation --subset
.venv/bin/python run_profile.py config/config_buildings_fs_PI_h96.yaml
.venv/bin/python optimize_parameters.py --config-path tuning_config/config_buildings_fs_PI_h96.yaml
```

The six zero-shot and few-shot config bundles cover all 12 independently fitted tasks.

### Weak-form SINDYc (WSINDYc)

`config/weak/` and `tuning_config/weak/` select `WSINDYc`. The model shares the SINDYc library, sparse ridge
regression, and 15-minute rollout. For each fitting window, one normalized polynomial test function weights
both the temperature increments and the corresponding library rows. The target is computed directly from
temperature levels by discrete summation by parts. Zero-shot pools intact windows sampled across source
buildings. Few-shot uses windows with half-width spacing from each target's training split. Forecasts use
the same covariate timing as SINDYc.

Tuning uses the SINDYc search space plus `weak_window` in {4, 8, 16} steps (1, 2, or 4 hours). The default
window is 8 steps. The parent Slurm launcher selects the variant as `wsindyc`.

The weak fit follows the idea of [Weak SINDy](https://arxiv.org/abs/2005.04339) and its
[extension with control inputs](https://doi.org/10.1098/rspa.2026.0413), applied directly to the benchmark's
discrete-time SINDYc equation.
The options of `run.py` are described in `ctf4science/windowed_runner.py`.
