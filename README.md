Github Actions status:
[![pytest](https://github.com/saullocastro/structsolve/actions/workflows/pytest.yml/badge.svg)](https://github.com/saullocastro/structsolve/actions/workflows/pytest.yml)
[![Deploy](https://github.com/saullocastro/structsolve/actions/workflows/pythonpublish.yml/badge.svg)](https://github.com/saullocastro/structsolve/actions/workflows/pythonpublish.yml)

Coverage status:
[![codecov](https://github.com/saullocastro/structsolve/actions/workflows/coverage.yml/badge.svg)](https://github.com/saullocastro/structsolve/actions/workflows/coverage.yml)
[![Codecov Status](https://codecov.io/gh/saullocastro/structsolve/branch/main/graph/badge.svg?token=NNHK0SFZNH)](https://codecov.io/gh/saullocastro/structsolve)

Structural analysis solvers tailored for semi-analytical models
===============================================================

- Linear statics: [K]{u} = {f}
- Eigensolver for Linear buckling: ([K] + lambda[KG]){u} = 0
- Eigensolver for dynamics: ([K] + lambda^2[M]){u} = 0
- Sparse eigenvalue solvers first, verified, with dense solvers only as a
  last resort, also in the browser (Pyodide) and with the Intel MKL versions
  that break ARPACK
- Nonlinear statics using Newton-Raphson 
- Nonlinear statics using a stabilized Newton-Raphson method that passes
  local folds and mode jumps under load control
- Nonlinear statics using the Arc-Length method
- Support for unsymmetric problems, such as those involving follower forces
- Load vectors that depend on the load factor, e.g. prescribed displacements
  imposed exactly as linear constraints

Currently these solvers are pretty much compatible with my other repository
[panels](https://github.com/saullocastro/panels).


Running in the browser
======================

`structsolve` is pure Python and runs in the browser with
[Pyodide](https://pyodide.org), which distributes NumPy and SciPy:

```python
import micropip
await micropip.install("structsolve")
```

There SciPy uses OpenBLAS: the cap of the `ncv` of ARPACK against the faulty
Intel MKL is not applied, `linear_solver='pardiso'` is not available (it calls
Intel oneMKL), and the reference cycles of SciPy's ARPACK wrappers are
collected after each call, so that the WebAssembly heap is not exhausted.


Citing this library
===================

Saullo G. P. Castro (2026). Structural analysis solvers tailored for semi-analytical models (Version 0.15.1). Zenodo. DOI: https://doi.org/10.5281/zenodo.2581212.


Documentation
=============

The documentation is available on: https://saullocastro.github.io/structsolve.



History
=======

See [CHANGELOG.md](CHANGELOG.md) for the details of each version.

* version 0.15.1 (2026-12-01)
    - `NL_method='stabilized_NR'`: the correction of the damped state to the undamped equilibrium has no divergence check by default and stops only after `stabilization_max_iter` corrections or at a residual that is not finite, such that it converges where its residual first grows by orders of magnitude near a mode jump, instead of accepting a damped state; new option `Analysis.stabilization_correction_divergence_factor` (default `None`) for such a check
    - Notebook `ex_stabilized_newton_raphson` stored with the outputs of the present version; new tests of the correction and of the new option

* version 0.14.0 (2026-11-28)
    - `Analysis.NL_method='stabilized_NR'`: load-controlled Newton-Raphson that passes the increments where the plain iterations fail, e.g. local folds and mode jumps of postbuckled stiffened panels, with viscous forces in the pseudo-time of the load factor (`Analysis.stabilization_factor`) and a correction of the damped state to the undamped equilibrium, each stage with its own iteration control (`Analysis.stabilization_max_iter`, `stabilization_divergence_factor`) and the increment growth of `stabilization_inc_growth`; the status of each accepted state (`'undamped'`, `'corrected'`, or `'damped'`, not an equilibrium) in `Analysis.stabilization_status` and the residual of the damped-only states in `Analysis.damped_residuals`
    - New notebook `ex_stabilized_newton_raphson`, new tests `tests/test_stabilized_newton_raphson.py`

* version 0.13.2 (2026-11-28)
    - `Analysis.linear_solver='pardiso_lu'`: the unsymmetric LU factorization of MKL PARDISO with the analysis kept per sparsity pattern and every solution checked by its residual, with fallbacks to the improved two-level factorization of oneMKL and to SuperLU
    - `Analysis.linear_solver='dense_lu'`: the dense LU factorization of LAPACK, with the inertia from the pivots
    - Docstrings of `callbacks.converged` and of the LU factorizations completed; new tests of `Analysis.on_converged` with a softening spring, against its exact path; the notebooks stored with the outputs of the present version

* version 0.12.0 (2026-11-23)
    - `Analysis.on_converged`: a callable called once after every converged increment of the non-linear analyses, never for a rejected or cut increment, to update the internal variables of path-dependent models, e.g. the damage of a cohesive zone

* version 0.11.0 (2026-11-13)
    - `freq` with the dense solvers (`sparse_solver=False`) solves the shifted inverse problem, accurate for the lowest natural frequencies of stiff models, e.g. with penalty springs, and warns when one of the lowest eigenpairs fails the residual check
    - `freq` accepts the eigenpairs of the sparse solvers whose residual is at the round-off when the inertia of `K - s M` confirms the eigenvalue, instead of falling back to the dense solver or raising an error
    - Arc-length methods: the final load factor is reached once, without a duplicated end point when the increments sum to it up to the round-off
    - Every test runs in less than 30 s; the comparisons of the cylinder of Simo, Fox and Rifai (1990) with the literature are in the notebook `simo1990_cylinder_postbuckling`

* version 0.10.0 (2026-11-03)
    - Arc-length corrections: line search and early divergence check; indirect displacement control and generalized displacement control; weights of the degrees of freedom in the arc-length norm
    - Stability along the path: the number of negative eigenvalues of the tangent with PARDISO (`linear_solver='pardiso'`, `inertia=True`), increments cut when it jumps (`max_inertia_jump`) and switching to the bifurcated branch along the critical eigenvector (`branch_switching`)
    - Linear constraints of the solution, `C^T c = 0`, by a border of the factorizations; stop criteria and `final_load_factor`; restart of the non-linear analyses from `path_state`
    - Cheaper factorizations: the linear solutions use `linear_solver`, and the null rows and columns, the symmetry check and the scaling of PARDISO cost less

* version 0.9.4 (2026-10-28)
    - Crisfield's convergence criterion is the default of the non-linear analyses, `Analysis.convergence = 'crisfield'`, with `relTOL = 1e-9`: the residual and the reference forces are measured with the norm scaled by the diagonal of `calc_kC()` over the free degrees of freedom; the former check is kept with `convergence = 'relative'`
    - With both convergence criteria, an iteration also converges at the round-off floor of its residual, `3 eps ||(|K_C0| |c|)||`: the arc-length methods trace the snap-through of a low arch at `relTOL = 1e-9` through the null load where they stopped
    - `lb` returns the negative load multipliers closest to zero after the positive ones, and a tensile reference load no longer needs the dense fallback
    - `freq(sort=True)` sorts and filters `lambda2` together with the eigenvectors, and neither rigid-body modes nor eigenpairs with an eigenvalue close to zero whose backward error is at the round-off, e.g. pre-stressed close to buckling, fail the verification of the residuals any more
    - arc-length solvers: a converged step that points back along the path is repeated with half the arc length, instead of being accepted
    - documentation published again: pandoc installed in the documentation workflow
    - `lb` and `freq` no longer reset the registry of the warnings already shown, which made a warning of the caller under the `'default'` action be shown again after each call
    - The residual is `R = Fint - lbd*Fext`, the convention of `structfea.solver` and `panels`, with `K_T dc = -R` in the Newton-Raphson corrections and `dR/dlbd = -Fext`; the solutions are bitwise identical
    - `structsolve.convergence`: the round-off floor cites Higham (2002), Sec. 3.5, for the componentwise bound of the rounding error of a matrix-vector product
* version 0.8.0 (2026-10-14)
    - Fewer evaluations and factorizations, same solutions: `dR/dlbd` is evaluated together with the tangent stiffness matrix only, Newton-Raphson reuses the factorization of the tangent while it is not updated, the follower linear static analysis factorizes `K0` once, and `lb` estimates its shift and the inertia of `K` once for all its attempts
* version 0.7.0 (2026-10-13)
    - `calc_fext` may declare the keyword argument `lbd` and then receives the current load factor with the configuration, for prescribed displacements imposed exactly as linear constraints; the solvers use `dR/dlbd` for the arc-length scale, the first Newton-Raphson predictor and the relative convergence criterion. Callables without `lbd` behave as before
* version 0.6.1 (2026-10-08)
    - Pyodide support: `await micropip.install("structsolve")` in the browser, and the whole test suite runs in Pyodide in GitHub Actions
    - `lb` and `freq` always run the sparse solvers first, whatever the size of the problem, with verified results; the dense solvers are only a last resort within `max_dense_size`, with a `DenseFallbackWarning`
    - ARPACK's `ncv` is capped at 32 when SciPy is linked against the Intel MKL versions whose `dsteqr` is faulty (new `structsolve.arpackutils`), computing more than 15 eigenpairs in passes whose eigenvectors are made orthonormal with a Rayleigh-Ritz projection
    - Unsymmetric `lb`: a shift search finds the lowest positive real load multiplier, instead of silently returning negative or complex ones
    - The test extra no longer requires `buckling` and `composites`
* version 0.5.3 (2026-10-06)
    - Configuration-dependent loads, e.g. follower pressures: the load factor
      is passed to the callables that accept `inc`, and the arc-length
      methods use the load vector of the current configuration
    - Unsymmetric matrices in `lb` (automatic detection), `freq` (residual
      check, optional symmetric solvers, kinetic criterion) and `solve`
    - The unsymmetric solvers of `lb` and `freq` use the complex LAPACK
      drivers of `scipy.linalg.eig`, avoiding crashes of the Python process
      with Intel MKL 2025.0.0
    - Linear static analysis with configuration-dependent loads in
      `Analysis.static(NLgeom=False)`
* version 0.4.3 (2026-09-17)
    - Fixed the eigenvalue shift of the sparse solver of `lb`, which could
      return buckling loads higher than the critical ones
    - Fixed wrong buckling loads of the sparse solver of `lb` when SciPy is
      linked against Intel MKL 2024.2.0 to 2025.0.0 (e.g. Anaconda on
      Windows), whose `dsteqr` routine breaks ARPACK
    - `lb` condenses out the dofs where `KG` is null and solves small
      condensed problems with a dense solver
    - `lb` verifies the eigenpairs of the sparse solver, raising an error
      instead of returning wrong results
    - The sparse solver of `lb` returns the load multipliers sorted as the
      dense solver
    - Newton-Raphson with full Newton iterations and a relative convergence
      criterion by default, reaching quadratic convergence with exact tangent
      stiffness matrices
    - Fixed the load-factor bookkeeping of Newton-Raphson, which could finish
      before reaching the full load
    - Arc-length methods (Riks and Crisfield) rewritten, able to trace limit
      points, snap-through and snap-back until a load factor of exactly 1.0
    - Sphinx documentation
* version 0.3.1 (2026-04-09)
    - Robust estimation of the eigenvalue shift for singular matrices in
      `freq` and `lb`, and new `skip_null_cols` argument
    - Python 3.14 support
    - Estimation of the eigenvalue shift in `freq` and `lb`
    - Packaging with `pyproject.toml`, GitHub Actions and a test suite
* version 0.2.2 (2019-03-02)
    - Release of 0.2.1 with an updated distribution
    - Fixed the dense solver of `freq`
    - `freq` returns the eigenvalues `lambda**2` instead of the natural
      frequencies
* version 0.1.0 (2018-06-23)
    - First release, with the solvers from `compmech`

License
-------
Distributed in the 3-Clause BSD license (https://raw.github.com/saullocastro/structsolve/master/LICENSE).

Contact: S.G.P.Castro@tudelft.nl

