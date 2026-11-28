"""Stabilized Newton-Raphson solver for non-linear static analyses

Selected with ``Analysis.NL_method = 'stabilized_NR'``. A load-controlled
Newton-Raphson solver that passes the load factors at which the plain
iterations fail, e.g. local folds and mode jumps of the postbuckling of
stiffened panels, with viscous stabilization and a correction to the
undamped equilibrium. The implementation is shared with the
Newton-Raphson solver, see :mod:`.newton_raphson`.

"""
from .logger import msg
from .newton_raphson import _solver_NR


def _solver_stabilized_NR(an, silent=False):
    r"""Newton-Raphson solver with load control and viscous stabilization

    Used by :meth:`.Analysis.static` when ``NL_method='stabilized_NR'``.
    Runs :func:`.newton_raphson._solver_NR` with ``stabilized=True``: the
    load factor is incremented as with ``NL_method='NR'``, and every
    increment is solved in up to three stages:

    1. the Newton-Raphson iterations of
       :func:`.newton_raphson._NR_iterations` from the predictor
       extrapolated from the previous converged increment;
    2. when they fail, the iterations on the equilibrium with viscous
       forces proportional to the change of the solution since the last
       converged state, see
       :func:`.newton_raphson._stabilized_iterations`;
    3. when these converge, the Newton-Raphson iterations without viscous
       forces again, from the damped state.

    A state from stage 1 is recorded as ``'undamped'`` and one from stage 3
    as ``'corrected'`` in ``an.stabilization_status``; both satisfy the
    convergence criteria of the undamped equilibrium. When stage 3 fails,
    the damped state of stage 2 is accepted and recorded as ``'damped'``,
    with the relative residual of its undamped equilibrium in
    ``an.damped_residuals`` and a warning. When stage 2 fails, the load
    increment is multiplied by ``INC_CUT_FACTOR`` and the increment starts
    again at stage 1. The load increment is multiplied by
    ``an.stabilization_inc_growth``, limited by ``an.maxInc``, after an
    ``'undamped'`` state reached with at most
    ``an.stabilization_inc_growth_max_iter`` corrections, also after a
    cut, and is kept after the other states.

    The viscous forces are scaled by ``an.stabilization_factor``. Each
    stage stops after ``an.stabilization_max_iter`` corrections or at a
    residual that is not finite; stages 1 and 2 also stop when their
    residual grows by ``an.stabilization_divergence_factor``, and stage 3
    when it grows by ``an.stabilization_correction_divergence_factor``,
    never with its default ``None``, see
    :func:`.newton_raphson._check_divergence_stabilized`, instead of the
    checks of ``NL_method='NR'`` (``an.maxNumIter``, ``an.too_slow_TOL``,
    ``an.early_divergence``). All the
    other options of ``NL_method='NR'`` apply to the three stages: the
    convergence criteria, the full or modified Newton-Raphson method, the
    line search, ``an.linear_solver``, the constraints and their values,
    the inertia, ``an.on_converged``, ``an.stop_criterion``,
    ``an.final_load_factor`` and ``an.restart_state``, the latter only
    from a ``path_state`` of ``'stabilized_NR'``.

    Parameters
    ----------
    an : :class:`.Analysis`
        Analysis object, the accepted load factors and solutions are
        appended to ``an.increments`` and ``an.cs``, and their status to
        ``an.stabilization_status`` and ``an.damped_residuals``.
    silent : bool, optional
        A boolean to tell whether the log messages should be printed.

    Raises
    ------
    ValueError
        When ``an.stabilization_factor`` is not a positive finite number,
        when the other ``an.stabilization_*`` options are not valid, see
        :func:`.newton_raphson._stabilization_control`, when
        ``an.final_load_factor`` is ``None``, or for the invalid
        options of :func:`.newton_raphson._solver_NR`.

    Notes
    -----
    The equilibrium at the load factor `\lambda_{n+1} = \lambda_n +
    \Delta\lambda` is `\boldsymbol{R}(\boldsymbol{c}) =
    \boldsymbol{F}_{int}(\boldsymbol{c}) - \lambda_{n+1}
    \boldsymbol{F}_{ext} = \boldsymbol{0}`. Where the equilibrium path has
    a limit point or a fold in the load factor, or where the solution
    jumps to another buckling pattern, there is no equilibrium near the
    last converged state `\boldsymbol{c}_n`, and the Newton-Raphson
    iterations fail at every load increment beyond it, whereas the
    arc-length methods may turn back along the path instead of going past
    the jump.

    The stabilization treats the load factor as a pseudo-time `t` and adds
    to the internal force vector the viscous forces of the damping matrix
    `\mu \boldsymbol{D}`, discretized by the backward Euler method over the
    increment, `\Delta t = \Delta\lambda`:

    .. math::

        \boldsymbol{R}_v(\boldsymbol{c}) = \boldsymbol{F}_{int}(\boldsymbol{c})
        + \frac{\mu}{\Delta\lambda} \boldsymbol{D} (\boldsymbol{c} -
        \boldsymbol{c}_n) - \lambda_{n+1} \boldsymbol{F}_{ext} =
        \boldsymbol{0}, \qquad \boldsymbol{D} = \mathrm{diag}(|K_{C0,11}|,
        \ldots, |K_{C0,NN}|)

    with `\mu` = ``an.stabilization_factor``, dimensionless, and
    `\boldsymbol{K}_{C0}` the linear stiffness matrix ``calc_kC()``,
    whose diagonal makes the viscous forces independent of the units of
    each degree of freedom, as the weights of Crisfield's criterion, see
    :mod:`.convergence`. The Jacobian of `\boldsymbol{R}_v` is
    `\boldsymbol{K}_T + (\mu/\Delta\lambda) \boldsymbol{D}`: the diagonal
    term makes it regular where `\boldsymbol{K}_T` is singular or
    indefinite and resists a large change of the solution within one
    increment, such that the iterations converge to a nearby damped state
    instead of failing. A smaller `\Delta\lambda` increases the viscous
    coefficient `\mu/\Delta\lambda`. The damped iterations start from
    `\boldsymbol{c}_n`, or, with ``an.constraint_values``, from the
    predictor of stage 1, which satisfies the constraints at
    `\lambda_{n+1}`.

    The damped state does not satisfy `\boldsymbol{R} = \boldsymbol{0}`:
    the viscous forces are the residual of its undamped equilibrium. Stage
    3 removes them: the Newton-Raphson iterations of `\boldsymbol{R}` start
    from the damped state, which is closer to an equilibrium beyond the
    jump than the extrapolated predictor of stage 1. A corrected state is
    an equilibrium of `\boldsymbol{R}` to the tolerance of the convergence
    criteria, such that the viscous forces do not accumulate along the
    path. A damped-only state, ``'damped'`` in ``an.stabilization_status``,
    is not an equilibrium: its relative residual in ``an.damped_residuals``
    measures how far it is from one, and stresses or displacements of such
    a state must not be read as those of an equilibrium.

    Near a mode jump the iterations of each stage may converge slowly, with
    a residual that does not decrease for several iterations. With `r_j`
    the residual norm of the convergence criterion at the iteration `j` of
    a stage, `r_1` that of its starting point, stages 1 and 2 therefore
    stop only after `N` = ``an.stabilization_max_iter`` corrections, at a
    residual that is not finite, or at the iteration `j` where `r_j > f
    r_1`, `f` = ``an.stabilization_divergence_factor``, without the
    too-slow check of ``NL_method='NR'``, which would stop iterations that
    converge and turn stage 1 into a stabilized increment. The divergence
    check stops stage 1 at the increment where the plain iterations would
    jump to an equilibrium far from `\boldsymbol{c}_n`, which is then
    reached through the damped state. Stage 3 has, by default, no
    divergence check: from the damped state, where the tangent stiffness
    matrix is nearly singular, its first corrections may increase `r_j` by
    several orders of magnitude before it converges, and stopping it would
    accept a damped state, which is not an equilibrium. With `f_c` =
    ``an.stabilization_correction_divergence_factor``, stage 3 also stops
    when `r_j > f_c r_1`. The ratio `r_j/r_1` depends on the norm of the
    criterion: the same iterations may exceed `f` or `f_c` with the scaled
    norm of ``convergence='crisfield'`` and not with the Euclidean norm of
    ``convergence='relative'``, or the opposite.

    With `\Delta\lambda_n` the last increment and `k` the number of
    corrections of an ``'undamped'`` increment, the next increment is

    .. math::

        \Delta\lambda_{n+1} = \begin{cases} \min(g \Delta\lambda_n,
        \Delta\lambda_{max}) & k \le k_g \\ \Delta\lambda_n &
        \text{otherwise} \end{cases}

    with `g` = ``an.stabilization_inc_growth``, `k_g` =
    ``an.stabilization_inc_growth_max_iter`` and `\Delta\lambda_{max}` =
    ``an.maxInc``, and `\Delta\lambda_{n+1} = \Delta\lambda_n` after a
    ``'corrected'`` or ``'damped'`` increment.

    The scheme does not guarantee:

    - that the equilibrium found after a jump is the one a dynamic process
      would reach: the viscous path is an artificial one, and another
      `\mu`, `\Delta\lambda` or predictor may give another equilibrium;
    - that the accepted states are stable: their stability is not checked,
      unless ``an.inertia`` records the inertia of the tangent stiffness
      matrix, see :func:`.newton_raphson._converged_state`;
    - that a state exists at every load factor: when the damped
      iterations fail, the increment is cut as with ``NL_method='NR'``,
      and the analysis stops at ``an.minInc``.

    The dissipated energy of the viscous forces relative to the strain
    energy or to the external work is not computed: the callables give
    neither the strain energy nor the work along the path between the
    converged states.

    The choices of this solver are the damping matrix from the diagonal of
    the linear stiffness matrix, the load factor as the pseudo-time, the
    start of the damped iterations from the last converged state and the
    correction of stage 3. The full and modified Newton-Raphson iterations
    of the three stages are those of [1]_ (Sections 1.2.2 and 1.2.3,
    pp. 8-13).

    References
    ----------
    .. [1] Crisfield, M.A., Non-linear Finite Element Analysis of Solids and
       Structures, Volume 1: Essentials, John Wiley & Sons, Chichester,
       1991.

    """
    msg('___________________________________________', level=1, silent=silent)
    msg('                                           ', level=1, silent=silent)
    msg('Stabilized Newton-Raphson solver', level=1, silent=silent)
    msg('___________________________________________', level=1, silent=silent)
    msg('Initializing...', level=1, silent=silent)
    _solver_NR(an, silent=silent, initialInc=None, stabilized=True)
