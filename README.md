# bofun

Bayesian optimization library with a `gpjax` backend.

## JAX runtime

This project is configured for the CUDA 12 JAX wheel because the current machine
has NVIDIA driver `535.288.01` with CUDA `12.2`, which satisfies JAX's CUDA 12
requirement but not CUDA 13's newer driver requirement.

Use the helper runner to enable `float64` and prefer GPU execution:

```bash
poetry run bash scripts/run_with_jax_env.sh python -c "import jax; print(jax.devices(), jax.config.jax_enable_x64)"
```

## Suggested layout

`gpjax` already provides GP models, kernels, and training primitives, so `bofun`
should avoid mirroring that API too closely. The cleaner split is:

```text
.
├─ pyproject.toml
├─ README.md
└─ src/
   └─ bofun/
      ├─ __init__.py
      ├─ acquisition/
      ├─ backends/
      │  └─ gpjax/
      ├─ core/
      ├─ data/
      ├─ models/
      ├─ optimizers/
      └─ utils/
```

## Why this is a better fit

- `data/`: backend-independent dataclasses for search spaces, observations, and
  output metadata.
- `models/`: BO-facing surrogate interfaces, including multi-output and
  multi-task abstractions.
- `backends/gpjax/`: translation layer from `bofun` abstractions to `gpjax`.
- `core/`: experiment state, ask-tell loop, and orchestration.
- `acquisition/` and `optimizers/`: acquisition functions and inner optimizers.

## Recommended first implementation step

Yes. Start from input data structures first.

That gives a stable contract for:

- single-output and multi-output observations
- optional task indices for multi-task BO
- bounds and parameter typing
- adapter code into `gpjax.Dataset` and downstream acquisition logic

The package currently includes that first layer in `src/bofun/data/`.

## Toy problems

For a standard multi-objective benchmark, use `bofun.problems.BraninCurrinProblem`.
This is `2 inputs, 2 objectives, 1 task`.

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_branin_currin.py
```

Initial design sampling helpers currently include:

- `sample_uniform`
- `sample_latin_hypercube`
- `sample_sobol`

And a thin initial-design workflow:

```python
from bofun import BraninCurrinProblem, generate_initial_design

problem = BraninCurrinProblem()
batch = generate_initial_design(problem, num_points=16, method="sobol", seed=0)
```

Multi-objective utilities are exposed with dimension-agnostic APIs:

- `dominates(a, b)`
- `is_non_dominated(y)`
- `pareto_front(y)`
- `hypervolume(y, reference_point)`
- `ReferencePoint.from_observations(y)`

At the moment, `hypervolume(...)` is publicly multi-dimensional but only the
2-objective implementation is provided internally.

Monte Carlo multi-objective acquisitions are also available:

- `expected_hypervolume_improvement`
- `q_expected_hypervolume_improvement`
- `q_noisy_expected_hypervolume_improvement`

For general multi-output BO, the recommended starting point is
`bofun.problems.MultiOutputBraninProblem`. This is `2 inputs, 2 outputs, 1 task`.

The two outputs are `objective` and `constraint`, which maps more naturally to
constrained Bayesian optimization than a generic auxiliary channel.
The intended feasibility rule is `constraint <= 0`.

```python
from bofun import GPJaxIndependentMultiTaskRegressor, MultiOutputBraninProblem

problem = MultiOutputBraninProblem(noise_std=0.01)
data = problem.sample_grid(num_points_per_axis=8)

model = GPJaxIndependentMultiTaskRegressor()
model.fit(data)
posterior = model.predict(data.x[:4])
```

To visualize the multi-output surfaces:

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_multioutput_branin.py
```

This writes `examples/output/multioutput_branin.png` by default.

To fit a GPJax ICM surrogate on the same problem:

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_multioutput_branin_icm.py
```

`bofun.problems.MultiTaskSineProblem` still provides a small multi-task,
multi-output regression problem for smoke tests and early BO experiments.

```python
from bofun import GPJaxIndependentMultiTaskRegressor, MultiTaskSineProblem

problem = MultiTaskSineProblem(noise_std=0.01)
data = problem.sample_grid(num_points_per_task=8)

model = GPJaxIndependentMultiTaskRegressor()
model.fit(data)
posterior = model.predict(data.x[:4])
```

To visualize the toy problem and the fitted surrogate:

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_multitask_toy.py
```

This writes `examples/output/multitask_toy.png` by default.

To switch the GPJax model builder to a different kernel:

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_multitask_toy.py --kernel matern32
```

The standard builders are also reusable from Python:

```python
from bofun import GPJaxIndependentMultiTaskRegressor, make_stationary_model_builder

model = GPJaxIndependentMultiTaskRegressor(
    model_builder=make_stationary_model_builder("matern32")
)
```

For a clearer multi-task example with a 2D search space, use
`bofun.problems.MultiTaskBraninProblem`. This is `2 inputs, 2 tasks, 1 output`.

```bash
poetry run bash scripts/run_with_jax_env.sh python examples/plot_multitask_branin.py
```
