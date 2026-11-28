"""Static analyses of a model given by callables (:class:`Analysis`)

The class :class:`Analysis` receives the callables that compute the force
vectors and the stiffness matrices of a model and runs a linear static
analysis, or a non-linear static analysis with the Newton-Raphson solver of
:mod:`.newton_raphson`, its stabilized variant of
:mod:`.stabilized_newton_raphson`, or the arc-length solvers of
:mod:`.arc_length`. The
optional keyword arguments of the callables are described in
:mod:`.callbacks`.

"""
from __future__ import absolute_import

import numpy as np

from .static import solve, _factorize, _FactorizationCache
from .logger import msg, warn
from . import callbacks
from .newton_raphson import (_check_convergence, _weights, _abs_matrix,
                             _constraint_matrix, _constraint_values,
                             _residual_projector)
from .newton_raphson import _solver_NR
from .stabilized_newton_raphson import _solver_stabilized_NR
from .arc_length_riks import _solver_arc_length_riks
from .arc_length_crisfield import _solver_arc_length_crisfield
from .displacement_control import _solver_displacement_control
from .generalized_displacement_control import (
    _solver_generalized_displacement_control)


class Analysis(object):
    r"""Class that embodies all data required for linear/non-linear analysis

    The structural model is defined by the callables passed to the
    constructor, which return the force vectors and stiffness matrices. The
    static analysis, linear or non-linear, is run with :meth:`.static`, whose
    solution is stored in the attributes ``increments`` and ``cs``.

    The non-linear analyses find the solution vectors ``c`` for which the
    internal force vector ``calc_fint(c)`` balances the external force
    vector ``calc_fext(inc=1.)`` scaled by the load factor, using the
    tangent stiffness matrix ``calc_kC(c, NLgeom=True) + calc_kG(c,
    NLgeom=True)``.

    The analysis parameters are attributes of this class, described in the
    following tables together with their default values:

    ============================  =============================================
    Non-Linear Algorithm          Description
    ============================  =============================================
    ``NL_method``                 ``str``, ``'NR'`` (default) for the
                                  Newton-Raphson method, see
                                  :func:`.newton_raphson._solver_NR`, or
                                  ``'stabilized_NR'`` for the Newton-Raphson
                                  method with viscous stabilization of the
                                  increments where it fails, see
                                  :func:`.stabilized_newton_raphson._solver_stabilized_NR`,
                                  or ``'arc_length_riks'`` and
                                  ``'arc_length_crisfield'`` for the arc-length
                                  methods, or ``'displacement_control'`` for
                                  the indirect displacement control, or
                                  ``'generalized_displacement_control'``,
                                  see
                                  :func:`.arc_length._solver_arc_length`
    ``control_vector``            ``array``, the vector
                                  `\boldsymbol{\psi}` of the controlled
                                  quantity `\boldsymbol{\psi}^\top
                                  \boldsymbol{c}` of
                                  ``NL_method='displacement_control'``, e.g.
                                  a unit vector that picks one degree of
                                  freedom, or a buckling mode. Default is
                                  ``None``
    ``control_scale``             ``float``, the reference value of the
                                  controlled quantity, which makes the step
                                  dimensionless. Default is ``None``, i.e.
                                  `|\boldsymbol{\psi}^\top
                                  \boldsymbol{u}_{ref}|`, its value in the linear solution for a
                                  load factor of 1
    ``line_search``               ``bool``, activates a safeguarding
                                  line-search, for the Newton-Raphson method
                                  only, see
                                  :func:`.newton_raphson._NR_iterations`.
                                  Default is ``False``
    ``max_iter_line_search``      ``int``, maximum number of iterations of the
                                  line-search. Default is ``20``
    ``arc_length_line_search``    ``bool``, activates a backtracking line
                                  search on the corrections of the arc-length
                                  methods, see
                                  :func:`.arc_length._solver_arc_length`.
                                  Default is ``False``
    ``branch_switching``          ``int``, number of bifurcation points at
                                  which the arc-length and the displacement
                                  control methods switch to the bifurcated
                                  branch, along the critical eigenvector,
                                  where the number of negative eigenvalues
                                  increases or decreases, which requires
                                  ``inertia``, see
                                  :func:`.arc_length._solver_arc_length`.
                                  Default is ``0``
    ``arc_length_weights``        ``array``, non-negative weights of the
                                  degrees of freedom in the norm of the
                                  arc-length constraint, e.g. 1 for the
                                  translations and 0 for their derivatives
                                  or the rotations, see
                                  :func:`.arc_length._solver_arc_length`.
                                  Default is ``None``, all equal to 1
    ``early_divergence``          ``bool``, stops a diverging step earlier,
                                  such that its increment is cut before the
                                  iterations are spent, see
                                  :func:`.newton_raphson._check_divergence`.
                                  Default is ``False``
    ``modified_NR``               ``bool``, activates the modified
                                  Newton-Raphson method, where the tangent
                                  stiffness matrix is not updated at every
                                  iteration. Default is ``False``, i.e. full
                                  Newton-Raphson
    ``compute_every_n``           ``int``, if ``modified_NR=True``, the tangent
                                  stiffness matrix is updated at every `n`
                                  iterations. Default is ``6``
    ``kT_initial_state``          ``bool``, if ``modified_NR=True``, tells if
                                  the tangent stiffness matrix should be
                                  calculated already at the first iteration of
                                  the analysis, which is required for example
                                  when initial imperfections take place.
                                  Otherwise the linear constitutive stiffness
                                  matrix is used. Default is ``True``
    ``stabilization_factor``      ``float``, dimensionless, with
                                  ``NL_method='stabilized_NR'``: the factor
                                  `\mu` of the viscous forces, the damping
                                  matrix being `\mu` times the absolute
                                  values of the diagonal of the linear
                                  stiffness matrix ``calc_kC()``, per unit
                                  of load factor, the pseudo-time; larger
                                  values stabilize more and move the damped
                                  states less within one increment.
                                  Default is ``1.e-5``
    ``linear_solver``             ``str``, factorization of the tangent
                                  stiffness matrix of the non-linear solvers,
                                  ``'splu'`` (default), the sparse LU of
                                  SuperLU, ``'pardiso'``, the symmetric
                                  indefinite factorization of PARDISO, which
                                  requires oneMKL, see :mod:`.pardiso`, and
                                  gives the number
                                  of negative eigenvalues,
                                  ``'pardiso_lu'``, the unsymmetric LU
                                  factorization of PARDISO, which requires
                                  oneMKL, checked by the residual of its
                                  solutions, with SuperLU as the fallback,
                                  or ``'dense_lu'``, the dense LU
                                  factorization of LAPACK, see
                                  :func:`.static._factorize`
    ``inertia``                   ``bool``, the tangent stiffness matrix is
                                  factorized at every converged increment of
                                  the non-linear analyses, and its number of
                                  negative eigenvalues (``'pardiso'``) and the
                                  sign of its determinant are recorded, such
                                  that limit points, bifurcations crossed and
                                  unstable branches are visible; not
                                  supported by ``linear_solver='pardiso_lu'``,
                                  which gives neither, a
                                  :class:`ValueError`. Default is ``False``
    ``inertia_num_eigvals``       ``int`` `k`, with ``inertia``: when the
                                  count of PARDISO is not available, e.g.
                                  for an unsymmetric tangent stiffness
                                  matrix, the number of its negative real
                                  eigenvalues among the `k` of smallest
                                  magnitude, scaled by the diagonal of the
                                  linear stiffness matrix, by shift-invert
                                  with ARPACK and the LU factorization of
                                  the converged state, see
                                  :func:`.newton_raphson._eigvals_inertia`.
                                  Default is ``None``, not computed
    ``max_inertia_jump``          ``int``, a converged increment whose number
                                  of negative eigenvalues changed by more
                                  than this value is repeated with a smaller
                                  increment, which requires ``inertia`` and
                                  ``linear_solver='pardiso'`` or
                                  ``inertia_num_eigvals``. Default is
                                  ``None``
    ``constraints``               ``array`` or sparse matrix `\boldsymbol{C}`,
                                  of shape ``(n, m)``, a 1-D array for one
                                  constraint: the linear constraints
                                  `\boldsymbol{C}^\top \boldsymbol{c} =
                                  \boldsymbol{0}` of the solution, e.g. an
                                  inertia relief or multipoint constraints,
                                  imposed by bordering every factorization
                                  of the stiffness matrices, see
                                  :func:`.static._factorize`, in the linear
                                  and the non-linear analyses. Default is
                                  ``None``
    ``constraint_values``         ``array`` `\boldsymbol{d}`, of shape
                                  ``(m,)``, the values of the constraints,
                                  `\boldsymbol{C}^\top \boldsymbol{c} =
                                  \lambda \boldsymbol{d}` along the
                                  non-linear path and `\boldsymbol{C}^\top
                                  \boldsymbol{c} = \boldsymbol{d}` in the
                                  linear analysis, e.g. a displacement or a
                                  rotation prescribed in proportion to the
                                  load factor, with or without external
                                  load, which requires ``constraints``.
                                  Default is ``None``, all null
    ``stop_criterion``            ``callable``, ``stop_criterion(an)`` is
                                  called after every converged increment of
                                  the non-linear analyses, which stop when it
                                  returns ``True``, e.g. a number of
                                  increments beyond the first limit point or
                                  a displacement measure, see
                                  :mod:`.stopping`. Default is ``None``
    ``on_converged``              ``callable``, ``on_converged(an)`` is
                                  called once after every converged
                                  increment of the non-linear analyses, when
                                  ``an.cs[-1]`` and ``an.increments[-1]``
                                  hold the new state, before
                                  ``stop_criterion`` and before the next
                                  increment starts, and never for an
                                  increment that is rejected or cut, e.g. to
                                  update the internal variables of a
                                  path-dependent material, such as the
                                  damage of a cohesive zone, which must only
                                  change with converged states, see
                                  :func:`.callbacks.converged`. Default is
                                  ``None``
    ``final_load_factor``         ``float``, the load factor at which the
                                  non-linear analyses finish, exactly, or,
                                  for the arc-length and displacement control
                                  methods, ``None``: the path is traced
                                  beyond any load factor until another stop,
                                  e.g. ``stop_criterion`` or
                                  ``maxArcLength``. Default is ``1.``
    ``restart_state``             ``dict``, the ``path_state`` of a previous
                                  analysis with the same ``NL_method``, from
                                  whose last converged increment the
                                  non-linear analysis continues. Default is
                                  ``None``
    ============================  =============================================

    ==============================================  ====================================
    Stabilized Newton-Raphson                       Description
    ==============================================  ====================================
    ``stabilization_max_iter``                      ``int``, with
                                                    ``NL_method='stabilized_NR'``:
                                                    maximum number of corrections of
                                                    each of the three stages of an
                                                    increment, which use this limit
                                                    and
                                                    ``stabilization_divergence_factor``,
                                                    or, for the correction,
                                                    ``stabilization_correction_divergence_factor``,
                                                    instead of ``maxNumIter``,
                                                    ``too_slow_TOL`` and the delayed
                                                    divergence check, see
                                                    :func:`.newton_raphson._check_divergence_stabilized`.
                                                    Default is ``25``
    ``stabilization_divergence_factor``             ``float``, with
                                                    ``NL_method='stabilized_NR'``: the
                                                    plain and the damped iterations
                                                    of an increment are stopped when
                                                    their residual norm becomes
                                                    larger than this factor times
                                                    that of their first iteration.
                                                    Default is ``1.e3``
    ``stabilization_correction_divergence_factor``  ``float`` or ``None``, with
                                                    ``NL_method='stabilized_NR'``: the
                                                    same factor for the correction to
                                                    the undamped equilibrium, which
                                                    starts from the damped state;
                                                    ``None`` for no divergence check,
                                                    the correction then stops only
                                                    after ``stabilization_max_iter``
                                                    corrections or at a residual that
                                                    is not finite. Default is
                                                    ``None``
    ``stabilization_inc_growth``                    ``float``, with
                                                    ``NL_method='stabilized_NR'``:
                                                    factor of the load increment after
                                                    an increment solved by the plain
                                                    Newton-Raphson iterations with at
                                                    most
                                                    ``stabilization_inc_growth_max_iter``
                                                    corrections, also after a cut,
                                                    limited by ``maxInc``; the
                                                    increment is kept after the other
                                                    increments, and
                                                    ``INC_GROWTH_FACTOR`` of
                                                    :mod:`.newton_raphson` is not
                                                    used. Default is ``1.5``
    ``stabilization_inc_growth_max_iter``           ``int``, see
                                                    ``stabilization_inc_growth``.
                                                    Default is ``6``
    ==============================================  ====================================

    ================   =================================================
    Incrementation     Description
    ================   =================================================
    ``initialInc``     initial load increment. In the arc-length
                       methods it defines the initial arc-length
                       increment, corresponding to a load factor
                       increment of ``initialInc`` along the initial
                       tangent. Default is ``0.1``
    ``minInc``         minimum increment; the analysis stops when the
                       load increment (Newton-Raphson) or the arc-length
                       increment (arc-length methods) becomes smaller
                       than ``minInc``. Default is ``1.e-4``
    ``maxInc``         maximum load increment, or maximum arc-length
                       increment for the arc-length methods. Default is
                       ``1.``
    ``maxArcLength``   maximum cumulative arc length covered by the
                       arc-length methods, dimensionless. Default is
                       ``18``
    ================   =================================================

    ====================    ============================================
    Convergence Criteria    Description
    ====================    ============================================
    ``convergence``         ``str``, ``'crisfield'`` (default) for
                            Crisfield's criterion, the residual scaled
                            with the diagonal of the linear stiffness
                            matrix over the free degrees of freedom, or
                            ``'relative'`` for the Euclidean norm of the
                            residual, see :mod:`.convergence`
    ``relTOL``              tolerance `\epsilon` of the relative force
                            imbalance: Crisfield's `\zeta \le` ``relTOL``,
                            or, with ``'relative'``, the norm of the
                            residual force vector smaller than ``relTOL``
                            times the largest norm between the external
                            and internal force vectors. Not used if
                            ``None``. Default is ``1.e-9``, the tight
                            tolerance of Crisfield's criterion with a
                            consistent tangent
    ``absTOL``              the convergence is also achieved when the
                            maximum absolute residual force is smaller
                            than this value, which depends on the units of
                            the model. Not used if ``None``. Default is
                            ``None``
    ``maxNumIter``          maximum number of iterations (corrections) of a
                            step; if achieved the increment is reduced.
                            Default is ``30``
    ``too_slow_TOL``        a step is considered too slow when the smallest
                            residual norm is not reduced by this fraction
                            over the last iterations; the increment is then
                            reduced. Default is ``0.005``
    ====================    ============================================

    Parameters
    ----------
    calc_fext : callable, optional
        ``calc_fext(inc=1., silent=False)``, must return a 1-D array with the
        external force vector. Required for linear and non-linear static
        analyses. The non-linear solvers call it with ``inc=1.`` and scale the
        returned vector by the load factor. It may declare the optional
        keyword arguments ``c``, the current configuration, and ``lbd``, the
        current load factor, and must then return the load vector of that
        configuration and load factor for a unit load factor, ``inc=1.``,
        see :mod:`.callbacks`. The linear static analysis never passes
        ``lbd``.
    calc_fint : callable, optional
        ``calc_fint(c, silent=False)``, must return a 1-D array with the
        internal force vector for the solution vector ``c``. Required for
        non-linear analyses. It may declare the optional keyword argument
        ``inc``, which then receives the current load factor, see
        :mod:`.callbacks`.
    calc_kC : callable, optional
        ``calc_kC(c=None, NLgeom=False, silent=False)``, must return a sparse
        matrix with the constitutive stiffness matrix. With ``c=None`` and
        ``NLgeom=False`` it must return the linear stiffness matrix, and with
        ``NLgeom=True`` the constitutive part of the tangent stiffness matrix
        at ``c``. Required for linear and non-linear static analyses. It may
        declare the optional keyword argument ``inc``, which then receives
        the current load factor in the calls with ``NLgeom=True``, see
        :mod:`.callbacks`.
    calc_kG : callable, optional
        ``calc_kG(c=None, NLgeom=False, silent=False)``, must return a sparse
        matrix with the geometric stiffness matrix at ``c``. It is called
        with ``NLgeom=True``. Required for non-linear analyses. It may
        declare the optional keyword argument ``inc``, which then receives
        the current load factor, see :mod:`.callbacks`. The sum of
        ``calc_kC`` and ``calc_kG`` may be unsymmetric.

    Attributes
    ----------
    increments : list
        Load factors of the converged increments, filled by :meth:`.static`.
    cs : list
        Solution vectors of the converged increments, filled by
        :meth:`.static`.
    num_negative_eigvals : list
        With ``inertia=True``, for each converged increment of a non-linear
        analysis, the number of negative eigenvalues of the tangent
        stiffness matrix on the degrees of freedom whose row or column is
        not null, ``None`` with ``linear_solver='splu'`` or ``'dense_lu'``,
        when PARDISO fell back to SuperLU for an unsymmetric matrix, or for
        a singular matrix, unless ``inertia_num_eigvals`` is given: the
        number of negative real eigenvalues among the
        ``inertia_num_eigvals`` of smallest magnitude is then recorded for
        the SuperLU and LAPACK factorizations. Empty otherwise.
    det_signs : list
        With ``inertia=True``, for each converged increment of a non-linear
        analysis, the sign of the determinant of the same matrix, ``1`` or
        ``-1``, ``0`` when it is singular. Empty otherwise.
    num_perturbed_pivots : list
        With ``inertia=True`` and ``linear_solver='pardiso'``, the number of
        pivots perturbed by PARDISO at each converged increment, which makes
        the count of negative eigenvalues uncertain when not zero; ``None``
        otherwise.
    branch_points : list
        With ``branch_switching``, the indices in ``increments`` of the
        converged increments from which the path was switched to a
        bifurcated branch.
    stabilization_status : list
        With ``NL_method='stabilized_NR'``, for each accepted increment,
        ``'undamped'`` when the Newton-Raphson iterations converged,
        ``'corrected'`` when they converged from the state of the
        stabilized iterations, both being an equilibrium to the tolerance
        of the convergence criteria, or ``'damped'`` when only the
        stabilized iterations converged, a state that is not an
        equilibrium. Empty otherwise.
    damped_residuals : list
        With ``NL_method='stabilized_NR'``, for each accepted increment,
        the relative residual of the equilibrium without viscous forces of
        a ``'damped'`` state, Crisfield's `\zeta` or the relative residual
        of ``convergence='relative'``, dimensionless, ``None`` for the
        other states. Empty otherwise.
    path_state : dict or None
        After each converged increment of a non-linear analysis, the state
        from which it can be continued, see ``restart_state``: the solution,
        the load factor, the next increment and the directions of the
        predictors.
    last_analysis : str
        Type of the last analysis run, ``'static'`` after :meth:`.static`.

    Notes
    -----
    For non-linear analyses, the internal force vector
    `\boldsymbol{F}_{int}(\boldsymbol{c})` must be in equilibrium with the external force
    vector scaled by the load factor `\lambda`:

    .. math::

        \boldsymbol{R} = \boldsymbol{F}_{int}(\boldsymbol{c}) - \lambda \boldsymbol{F}_{ext} = \boldsymbol{0}

    and the tangent stiffness matrix `\boldsymbol{K}_T = \boldsymbol{K}_C + \boldsymbol{K}_G`, given by the
    callables ``calc_kC`` and ``calc_kG``, should be the exact derivative of
    `\boldsymbol{F}_{int}` with respect to `\boldsymbol{c}`, `\boldsymbol{K}_T = \partial
    \boldsymbol{R}/\partial \boldsymbol{c}`, such that the Newton-Raphson
    iterations, `\boldsymbol{K}_T \delta \boldsymbol{c} = -\boldsymbol{R}`, converge
    quadratically. The convergence is checked by default with Crisfield's
    criterion, the residual and the reference force vectors scaled with the diagonal of the linear stiffness matrix
    ``calc_kC()`` over the free degrees of freedom, such that it does not
    depend on the units of each degree of freedom, e.g. translations and
    rotations, see :mod:`.convergence`; ``convergence = 'relative'`` uses
    the Euclidean norm of the residual instead.

    The line-search tries the full step first and only reduces it when it
    fails a sufficient-decrease test on the norm of the residual of the
    convergence criterion, see
    :func:`.newton_raphson._NR_iterations`.

    The arc length is dimensionless, with displacements scaled by the
    linear solution for a load factor of 1, such that in the linear regime
    an arc length of about ``sqrt(2)`` corresponds to a load factor
    increment of 1, see :func:`.arc_length._solver_arc_length`.

    Configuration-dependent loads, e.g. follower pressures, are supported
    through optional keyword arguments, passed only to the callables that
    declare them explicitly, see :mod:`.callbacks`:

    - ``calc_fint(c, inc=lbd)``, ``calc_kC(c, NLgeom=True, inc=lbd)`` and
      ``calc_kG(c, NLgeom=True, inc=lbd)`` receive the current load factor,
      such that ``calc_fint`` may contain the configuration-dependent part of
      the load, scaled by ``inc``, and ``calc_kC + calc_kG`` its derivative.
    - ``calc_fext(inc=1., c=c)`` must return the load vector of the
      configuration ``c`` for a unit load factor, minus the derivative of
      the residual with respect to the load factor, `-\partial
      \boldsymbol{R}/\partial \lambda`, used by the arc-length solvers.
    - ``calc_fext(inc=1., c=c, lbd=lbd)`` also receives the current load
      factor when it declares ``lbd``, for a derivative `\partial
      \boldsymbol{R}/\partial \lambda` that depends on the load factor, e.g. prescribed
      displacements imposed exactly as linear constraints, where the
      reference vector ``calc_fext(inc=1.)`` may be null. The solvers then
      use `-\partial \boldsymbol{R}/\partial \lambda` for the displacement scale of the
      arc-length methods, for the predictor of the first Newton-Raphson
      increment and as a reference of the convergence criterion, see
      :mod:`.callbacks`. The linear static analysis never passes
      ``lbd``.

    The tangent stiffness matrix may then be unsymmetric, which the solvers
    support, since they use LU factorizations.

    Examples
    --------
    Linear static analysis of two uncoupled springs:

    >>> import numpy as np
    >>> from scipy.sparse import diags
    >>> from structsolve import Analysis
    >>> an = Analysis(
    ...     calc_fext=lambda inc=1., silent=False: np.array([2., 2.]),
    ...     calc_kC=lambda c=None, NLgeom=False, silent=False:
    ...         diags([2., 4.]).tocsr())
    >>> increments, cs = an.static(silent=True)
    >>> increments, cs[0]
    ([1.0], array([1. , 0.5]))

    """
    __slots__ = ['NL_method', 'line_search', 'max_iter_line_search',
            'arc_length_line_search',
            'early_divergence', 'arc_length_weights', 'control_vector',
            'control_scale', 'linear_solver', 'inertia',
            'constraints', 'constraint_values', 'stop_criterion',
            'on_converged', 'final_load_factor',
            'branch_switching', 'max_inertia_jump', 'inertia_num_eigvals',
            'restart_state', 'path_state', 'branch_points',
            'num_negative_eigvals', 'det_signs', 'num_perturbed_pivots',
            'stabilization_factor', 'stabilization_status',
            'stabilization_max_iter', 'stabilization_divergence_factor',
            'stabilization_correction_divergence_factor',
            'stabilization_inc_growth', 'stabilization_inc_growth_max_iter',
            'damped_residuals',
            'modified_NR', 'compute_every_n',
            'kT_initial_state', 'initialInc', 'minInc', 'maxInc',
            'maxArcLength', 'convergence', 'absTOL', 'relTOL', 'maxNumIter',
            'too_slow_TOL',
            'increments', 'cs', 'last_analysis', 'calc_fext', 'calc_kC',
            'calc_fint', 'calc_kG', '_factorization_cache',
            '_inertia_scaling']


    def __init__(self, calc_fext=None, calc_fint=None, calc_kC=None,
            calc_kG=None):
        # non-linear algorithm
        self.NL_method = 'NR'
        self.line_search = False
        self.max_iter_line_search = 20
        self.arc_length_line_search = False
        self.early_divergence = False
        self.arc_length_weights = None
        self.control_vector = None
        self.control_scale = None
        self.linear_solver = 'splu'
        self.inertia = False
        self.constraints = None
        self.constraint_values = None
        self.stop_criterion = None
        self.on_converged = None
        self.final_load_factor = 1.
        self.branch_switching = 0
        self.max_inertia_jump = None
        self.inertia_num_eigvals = None
        self.restart_state = None
        self.modified_NR = False
        self.compute_every_n = 6
        self.kT_initial_state = True
        self.stabilization_factor = 1.e-5
        self.stabilization_max_iter = 25
        self.stabilization_divergence_factor = 1.e3
        self.stabilization_correction_divergence_factor = None
        self.stabilization_inc_growth = 1.5
        self.stabilization_inc_growth_max_iter = 6
        # incrementation
        self.initialInc = 0.1
        self.minInc = 1.e-4
        self.maxInc = 1.
        self.maxArcLength = 18
        # convergence criteria
        self.convergence = 'crisfield'
        self.absTOL = None
        self.relTOL = 1.e-9
        self.maxNumIter = 30
        self.too_slow_TOL = 0.005

        # required methods
        self.calc_fext = calc_fext
        self.calc_fint = calc_fint
        self.calc_kC = calc_kC
        self.calc_kG = calc_kG

        # outputs to be filled
        self.increments = None
        self.cs = None
        self.num_negative_eigvals = None
        self.det_signs = None
        self.num_perturbed_pivots = None
        self.branch_points = None
        self.stabilization_status = None
        self.damped_residuals = None
        self.path_state = None

        # flag telling the last analysis
        self.last_analysis = ''
        # pattern-dependent work of the factorizations of a running analysis
        self._factorization_cache = None
        # scaling of the counts of inertia_num_eigvals of a running analysis
        self._inertia_scaling = None


    def static(self, NLgeom=False, silent=False):
        r"""General solver for static analyses

        The linear analysis solves the system of the linear stiffness matrix
        ``calc_kC()`` and the external force vector ``calc_fext()`` using
        :func:`.solve`. When the load depends on the configuration, i.e.
        ``calc_fext`` declares the keyword argument ``c``, see
        :mod:`.callbacks`, the load is evaluated in the current configuration
        and corrected by iterations that reuse one factorization of the
        linear stiffness matrix, starting from the solution of the reference
        load, until the convergence criteria ``relTOL`` and ``absTOL`` are
        satisfied, see :func:`.newton_raphson._check_convergence`, or
        ``maxNumIter`` iterations are done; a warning is printed when they do
        not converge and the last iterate is returned. The non-linear
        analysis uses the solver selected by the ``NL_method`` attribute.

        Parameters
        ----------
        NLgeom : bool, optional
            Flag to indicate whether a linear or a non-linear analysis is to
            be performed.
        silent : bool, optional
            A boolean to tell whether the log messages should be printed.

        Returns
        -------
        increments : list
            Load factors of the converged increments. A linear analysis
            returns ``[1.]``. Non-linear analyses finish at a load factor of
            exactly ``1.`` unless they are stopped earlier, see the
            documentation of each solver.
        cs : list
            Solution vectors of the converged increments.

        Raises
        ------
        ValueError
            When ``NLgeom=True`` and the ``NL_method`` attribute is not
            ``'NR'``, ``'stabilized_NR'``, ``'arc_length_riks'``,
            ``'arc_length_crisfield'``,
            ``'displacement_control'`` or
            ``'generalized_displacement_control'``, or when ``NLgeom=True``
            with the ``inertia`` attribute ``True`` and the
            ``linear_solver`` attribute ``'pardiso_lu'``, which gives
            neither the number of negative eigenvalues nor the sign of the
            determinant, or when ``NL_method='stabilized_NR'`` with a
            ``stabilization_factor`` that is not a positive finite number
            or other ``stabilization_*`` options that are not valid, see
            :func:`.newton_raphson._stabilization_control`.

        Notes
        -----
        The linear analysis solves `\boldsymbol{K}_C \boldsymbol{c} = \boldsymbol{F}_{ext}`. When the load
        depends on the configuration, the structure is still geometrically
        linear but the load is evaluated in the current configuration,
        `\boldsymbol{K}_C \boldsymbol{c} = \boldsymbol{F}_{ext}(\boldsymbol{c})`, which is solved by the load
        correction iterations

        .. math::

            \boldsymbol{c}_{k+1} = \boldsymbol{c}_k + \boldsymbol{K}_C^{-1}(\boldsymbol{F}_{ext}(\boldsymbol{c}_k)
                          - \boldsymbol{K}_C \boldsymbol{c}_k)

        starting from `\boldsymbol{c}_0 = \boldsymbol{K}_C^{-1} \boldsymbol{F}_{ext}`, the solution of the
        reference load ``calc_fext()``, with `\boldsymbol{F}_{ext}(\boldsymbol{c}_k)` given by
        ``calc_fext(inc=1., c=c_k)``. This is a fixed-point iteration
        without the load stiffness in the iteration matrix. For a follower
        load whose force vector is affine in `c`, `\boldsymbol{F}(\boldsymbol{c}) = \boldsymbol{F}_0 -
        \boldsymbol{K}_f \boldsymbol{c}`, this is the solution of `(\boldsymbol{K}_C + \boldsymbol{K}_f) \boldsymbol{c} =
        \boldsymbol{F}_0`, with the convergence rate of the spectral radius of
        `\boldsymbol{K}_C^{-1} \boldsymbol{K}_f`, i.e. of the ratio of the load to the lowest
        critical load of the linearized problem; beyond it the iterations
        diverge. The error is multiplied by `-\boldsymbol{K}_C^{-1} \boldsymbol{K}_f` at each
        iteration, whose spectral radius is `1/\min|\lambda|` over the load
        multipliers `\lambda` of `(\boldsymbol{K}_C + \lambda \boldsymbol{K}_f) \boldsymbol{u} = \boldsymbol{0}`,
        including the negative and complex ones.

        Examples
        --------
        Non-linear analysis of two hardening springs,
        ``fint = k*c + c**3``, with the Newton-Raphson solver:

        >>> import numpy as np
        >>> from scipy.sparse import diags
        >>> from structsolve import Analysis
        >>> k = np.array([1., 2.])
        >>> an = Analysis(
        ...     calc_fext=lambda inc=1., silent=False: np.array([2., 3.]),
        ...     calc_fint=lambda c, silent=False: k*c + c**3,
        ...     calc_kC=lambda c=None, NLgeom=False, silent=False:
        ...         diags(k + 3*c**2 if NLgeom else k).tocsr(),
        ...     calc_kG=lambda c=None, NLgeom=False, silent=False:
        ...         diags([0., 0.]).tocsr())
        >>> increments, cs = an.static(NLgeom=True, silent=True)
        >>> increments[-1], cs[-1].round(6)
        (1.0, array([1., 1.]))

        """
        self.increments = []
        self.cs = []
        self.num_negative_eigvals = []
        self.det_signs = []
        self.num_perturbed_pivots = []
        self.branch_points = []
        self.stabilization_status = []
        self.damped_residuals = []
        self.path_state = None

        if NLgeom:
            self.maxInc = max(self.initialInc, self.maxInc)
            msg('Started Non-Linear Static Analysis', silent=silent)
            solvers = {
                'NR': _solver_NR,
                'stabilized_NR': _solver_stabilized_NR,
                'arc_length_riks': _solver_arc_length_riks,
                'arc_length_crisfield': _solver_arc_length_crisfield,
                'displacement_control': _solver_displacement_control,
                'generalized_displacement_control':
                    _solver_generalized_displacement_control}
            if self.NL_method not in solvers:
                raise ValueError('{0} is an invalid NL_method'.format(self.NL_method))
            if self.inertia and self.linear_solver == 'pardiso_lu':
                # the unsymmetric LU of PARDISO gives neither the inertia
                # nor the sign of the determinant
                raise ValueError("Analysis.inertia = True is not supported "
                                 "by Analysis.linear_solver = 'pardiso_lu'; "
                                 "use 'splu', 'dense_lu' or 'pardiso'")
            # the work of the factorizations that depends only on the
            # pattern of the tangent stiffness matrix is reused
            self._factorization_cache = _FactorizationCache()
            self._inertia_scaling = None
            try:
                solvers[self.NL_method](self, silent=silent)
            finally:
                self._factorization_cache.close()
                self._factorization_cache = None
                self._inertia_scaling = None

        else:
            msg('Started Linear Static Analysis', silent=silent)
            fext = self.calc_fext(silent=silent)
            k0 = self.calc_kC(silent=silent)

            d = _constraint_values(self)
            if self.constraints is None:
                c = solve(k0, fext, silent=silent)
            else:
                c = _factorize(k0, constraints=_constraint_matrix(self))(fext,
                                                                         d)
            if callbacks.is_load_configuration_dependent(self):
                c = self._linear_static_follower(k0, c, silent)

            self.cs.append(c)
            self.increments.append(1.)
            msg('Finished Linear Static Analysis', silent=silent)

        self.last_analysis = 'static'

        return self.increments, self.cs


    def _linear_static_follower(self, k0, c, silent):
        r"""Load correction iterations of the linear static analysis with a
        configuration-dependent load, see :meth:`.static`"""
        msg('Configuration-dependent load: load correction iterations',
            level=2, silent=silent)
        w = _weights(self, k0)
        k0_abs = _abs_matrix(k0)
        proj = _residual_projector(self, w)
        # k0 is factorized once for all the corrections
        solve_k0 = None
        for iteration in range(1, self.maxNumIter + 1):
            fext = self.calc_fext(inc=1., c=c, silent=True)
            fint = k0 @ c
            R = fint - fext
            if proj is not None:
                R = proj(R)
            conv, Rnorm, Rrel, roundoff = _check_convergence(self, R, fint,
                    fext, w=w, Kc_abs=k0_abs @ np.abs(c), full_output=True)
            msg('Iteration: %d, %s = %1.3e%s' % (iteration, 'zeta' if
                self.convergence == 'crisfield' else 'relative ||R||', Rrel,
                ', converged at the round-off floor' if roundoff else ''),
                level=3, silent=silent)
            if conv:
                return c
            if not np.isfinite(Rnorm):
                break
            if solve_k0 is None:
                try:
                    solve_k0 = _factorize(k0,
                            constraints=_constraint_matrix(self))
                except RuntimeError:
                    break
            c = c + solve_k0(-R)
        warn('The load correction iterations did not converge, the load may '
             'exceed the critical load of the linearized problem', level=1,
             silent=silent)
        return c
