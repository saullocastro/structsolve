Convergence and troubleshooting of non-linear analyses
======================================================

The non-linear analyses of :class:`.Analysis` solve the equilibrium
`\boldsymbol{R} = \boldsymbol{F}_{int}(\boldsymbol{c}) - \lambda \boldsymbol{F}_{ext} = \boldsymbol{0}` in increments of the
load factor (Newton-Raphson) or of the arc length (Riks and Crisfield). The
attributes of :class:`.Analysis` listed below control the iterations of each
increment and the size of the increments.


Convergence criteria
--------------------

The criterion is selected with ``Analysis.convergence``, see
:mod:`.convergence` and :func:`.newton_raphson._check_convergence`:

- ``'crisfield'``, the default: Crisfield's criterion. Each component of a
  force-like vector is scaled with the diagonal of the linear stiffness
  matrix ``calc_kC()``, `d_j = K_{{C0}_{jj}}`, the entries of the
  diagonal scaling vector `\boldsymbol{d}`, over the free degrees of
  freedom, i.e. those whose row or column of ``calc_kC()`` is not null,

  .. math::

      \|v\|_{\boldsymbol{d}} = \sqrt{\sum_j v_j^2/|d_j|}, \qquad
      \zeta = \frac{\|\boldsymbol{R}\|_{\boldsymbol{d}}}{\max\left(
      \|\lambda \boldsymbol{F}_{ext}\|_{\boldsymbol{d}}, \|\boldsymbol{F}_{int}\|_{\boldsymbol{d}},
      \|\Delta\lambda \boldsymbol{F}_{ext}\|_{\boldsymbol{d}},
      \|\lambda \, \partial \boldsymbol{R}/\partial \lambda\|_{\boldsymbol{d}}\right)}

  and the iteration converged when `\zeta \le` ``relTOL``, default
  ``1e-9``. `\Delta\lambda \boldsymbol{F}_{ext}` is a reference of the arc-length
  methods only, and `-\lambda \, \partial \boldsymbol{R}/\partial \lambda` of load
  vectors that depend on the load factor, see :mod:`.callbacks`. The
  criterion does not depend on the units of each degree of freedom, e.g.
  translations and rotations, and the residual at the constrained degrees
  of freedom, e.g. a support reaction, does not enter it.
- ``'relative'``: the Euclidean norm of `\boldsymbol{R}` is not larger than
  ``relTOL`` times the largest Euclidean norm of the same references, over
  all the degrees of freedom. It does not depend on the units of the
  model as a whole, but it adds the squares of forces and of moments.

With either criterion, ``absTOL``, default ``None``, also accepts an
iteration whose largest absolute value of `\boldsymbol{R}` is not larger than
``absTOL``, a force in the units of the model. ``None`` disables a
tolerance, and at least one must be given. The divergence and too-slow
checks and the line search use the norm of the selected criterion.

A tolerance below the round-off error of `\boldsymbol{R}` cannot be met, and every
step would then fail, e.g. under large self-equilibrated axial forces near
a null load. With either criterion, an iteration has therefore also
converged when its residual is at the round-off floor,

.. math::

    \|\boldsymbol{R}\|_{\boldsymbol{d}} \le C \varepsilon \, \| |\boldsymbol{K}_{C0}| \, |\boldsymbol{c}| \|_{\boldsymbol{d}}

with the Euclidean norm with ``'relative'``, `\varepsilon` the machine
precision, `|\boldsymbol{K}_{C0}|` and `|\boldsymbol{c}|` the elementwise absolute values of
``calc_kC()`` and of the solution, and `C` =
``convergence.ROUNDOFF_FACTOR`` `= 3`, see :func:`.convergence.roundoff_floor`;
`\zeta` may then be larger than ``relTOL``, and the log messages mark these
iterations. ``ROUNDOFF_FACTOR = 0`` disables the floor.


Increments and iterations
-------------------------

- ``initialInc``: first load increment; with the arc-length methods, the
  first arc length, corresponding to a load factor increment of
  ``initialInc`` along the initial tangent.
- ``maxInc`` and ``minInc``: largest and smallest increment. The analysis
  stops when a step fails with an increment smaller than ``minInc``.
- ``maxNumIter``: corrections per step before the step is repeated with a
  smaller increment; ``too_slow_TOL`` and the module constants of
  :mod:`.newton_raphson` detect diverging and too slow iterations.
- ``maxArcLength``: cumulative arc length after which the arc-length
  methods stop, with ``arc_length.MAX_NUM_STEPS`` converged steps at most.
- ``modified_NR``, ``compute_every_n``, ``kT_initial_state`` and
  ``line_search``: variants of the iterations, see :class:`.Analysis`.


Detecting a run that did not finish
-----------------------------------

The analyses finish at the load factor exactly ``1.0`` unless they stop
earlier, and ``an.increments`` and ``an.cs`` keep only the converged
increments. A run that did not finish is detected with::

    an.static(NLgeom=True)
    if not an.increments or an.increments[-1] != 1.:
        ...  # stopped at an.increments[-1], or no increment converged

The log messages of the solvers give the reason, e.g. ``WARNING: Minimum
step size ... achieved!``; they are not printed with ``silent=True``, see
:doc:`conventions`. A finished run is not necessarily a continuous path:
beyond a limit point, the load-controlled Newton-Raphson method may converge
to another branch of the equilibrium path, which a jump of the solution
between increments reveals. The arc-length methods trace the path through
the limit point.


Folds and mode jumps under load control
---------------------------------------

In the postbuckling of stiffened panels the skin may change its buckle
pattern between two load levels: the equilibrium path has a local fold, or
the solution jumps to another pattern, and near the last converged state
there is no equilibrium at a slightly larger load factor. The
load-controlled Newton-Raphson method then fails at every increment, down
to ``minInc``, and stops; the arc-length methods follow the fold and may
turn back along it instead of going past the jump.

``Analysis.NL_method = 'stabilized_NR'``, see
:func:`.stabilized_newton_raphson._solver_stabilized_NR`, keeps the load
control and solves an increment that fails with viscous forces in the
pseudo-time of the load factor,

.. math::

    \boldsymbol{F}_{int}(\boldsymbol{c}) + \frac{\mu}{\Delta\lambda}
    \boldsymbol{D} (\boldsymbol{c} - \boldsymbol{c}_n) - \lambda_{n+1}
    \boldsymbol{F}_{ext} = \boldsymbol{0}

with `\boldsymbol{D}` the absolute values of the diagonal of the linear
stiffness matrix, the scaling of Crisfield's criterion, and `\mu` =
``Analysis.stabilization_factor``. The damped state is not an equilibrium,
so it is corrected by the Newton-Raphson iterations without viscous
forces, which start from it. Each accepted state has a status in
``Analysis.stabilization_status``:

- ``'undamped'``: the Newton-Raphson iterations converged, as with
  ``NL_method = 'NR'``;
- ``'corrected'``: they converged from the damped state, an equilibrium to
  the tolerance of the convergence criteria;
- ``'damped'``: only the damped iterations converged; the state is not an
  equilibrium, and ``Analysis.damped_residuals`` gives its relative
  residual, the viscous forces measured by the convergence criterion.

Each increment is solved in up to three stages: the Newton-Raphson
iterations from the extrapolated predictor; when they fail, the damped
iterations; when these converge, the correction, i.e. the Newton-Raphson
iterations without viscous forces from the damped state. When the damped
iterations fail the increment is cut; when the correction fails the
damped state is accepted. Near a mode jump the iterations may converge
slowly, with a residual that stagnates for several iterations; the three
stages therefore stop only after ``Analysis.stabilization_max_iter``
corrections or at a residual that is not finite, without the too-slow
check of ``NL_method = 'NR'``. The plain and the damped iterations also
stop when their residual grows by
``Analysis.stabilization_divergence_factor`` over that of their first
iteration. The correction has no such check by default: from the damped
state, where the tangent stiffness matrix is nearly singular, its first
iterations may increase the residual by several orders of magnitude
before converging to the equilibrium beyond the jump, and stopping them
would accept a state that is not an equilibrium;
``Analysis.stabilization_correction_divergence_factor`` sets a factor for
it. The growth of the residual is measured in the norm of the convergence
criterion, so that the same iterations may be stopped with one criterion
and not with the other. The load increment grows by
``Analysis.stabilization_inc_growth`` only after an increment that the
plain iterations solved within a few corrections.

The path is then a sequence of equilibria joined by jumps where the
status is ``'corrected'``, with possibly some ``'damped'`` states in
between, whose stresses and displacements must not be read as those of an
equilibrium. The method finds an equilibrium beyond the jump, not
necessarily the one that a dynamic analysis would reach, and it does not
check its stability; ``Analysis.inertia`` records the inertia of the
tangent stiffness matrix at the accepted states. A larger `\mu`
stabilizes more and moves the damped state less within one increment;
which states are corrected, and the number of increments, depend on `\mu`
and on the increments, and the default `\mu = 10^{-5}` may need to be
changed for a given model.


Checking the tangent stiffness matrix
-------------------------------------

The tangent stiffness matrix ``calc_kC + calc_kG`` must be the derivative
of ``calc_fint``, `\boldsymbol{K}_T = \partial \boldsymbol{F}_{int}/\partial \boldsymbol{c}`. An inconsistent
tangent stiffness matrix, e.g. a missing geometric stiffness matrix, does
not change the converged solution, which is controlled by the residual, but
the convergence becomes linear and may fail, such that the steps are cut
and the analysis may stop. Two checks:

- the order of convergence of the iterations, quadratic with an exact
  tangent stiffness matrix and full Newton-Raphson, in the log messages of
  the iterations;
- central finite differences of ``calc_fint`` compared with ``calc_kC +
  calc_kG`` at a few configurations.


Examples
--------

The analytic problems of ``tests/analytic_problems.py``. A
finite-difference check of the tangent
stiffness matrix:

.. literalinclude:: ../../tests/test_newton_raphson.py
    :pyobject: tangent_error

.. literalinclude:: ../../tests/test_newton_raphson.py
    :pyobject: test_tangent_consistency_finite_differences

An inconsistent tangent stiffness matrix:

.. literalinclude:: ../../tests/test_newton_raphson.py
    :pyobject: test_inconsistent_tangent_converges_linearly

A tolerance that cannot be met, with the round-off floor disabled, and a
run stopped by ``maxArcLength``:

.. literalinclude:: ../../tests/test_newton_raphson.py
    :pyobject: test_nr_unreachable_tolerance_stops_without_increments

.. literalinclude:: ../../tests/test_arc_length.py
    :pyobject: test_arc_length_maxArcLength

Load control beyond a limit point:

.. literalinclude:: ../../tests/test_newton_raphson.py
    :pyobject: test_nr_jumps_over_limit_point

The stabilized Newton-Raphson method where the plain one stops at the limit
point:

.. literalinclude:: ../../tests/test_stabilized_newton_raphson.py
    :pyobject: test_passes_limit_point_where_newton_raphson_stops

The correction from the damped state with and without its divergence
check:

.. literalinclude:: ../../tests/test_stabilized_newton_raphson.py
    :pyobject: test_correction_without_divergence_check

Both criteria give the same increments and solutions when the forces and
the displacements of a model are scaled:

.. literalinclude:: ../../tests/test_arc_length.py
    :pyobject: test_units_independence

Only Crisfield's criterion is independent of the units of each degree of
freedom, and only it ignores the residual of a support:

.. literalinclude:: ../../tests/test_arc_length.py
    :pyobject: rescaled_dof_problem

.. literalinclude:: ../../tests/test_arc_length.py
    :pyobject: test_crisfield_criterion_units_invariance

.. literalinclude:: ../../tests/test_arc_length.py
    :pyobject: test_crisfield_criterion_free_dofs_only
