import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import splev, splrep

from ..model import Model
from ..utils import Cheb, _warn, normalized_time

# Dominant Lyapunov exponent lambda1(beta), measured with dev/NTSA (perturbation
# growth, n_pert=4, saturation-at-attractor-scale verified; 2026-08-05) at the
# class-default configuration (tau=1.5e-3, C1=0.05, C2=0.01, law='sqrt').
# Chaotic points only: beta <= 7 is a period-2 limit cycle, 7.7-8.5 is
# frequency-locked, and beta ~ 18 re-laminarizes to period-3 — outside the
# chaotic range t_lyap falls back to t_CR (the honest timescale there, mirroring
# the previous getattr(model, 't_lyap', model.t_CR) idiom: Rijke had no t_lyap).
# Extend with {beta: lambda1} pairs from converged dev/NTSA runs.
_LAM1_MEASURED = {12.0: 161.0, 16.0: 161.0}

# Named regimes along the beta route (class-default tau/C1/C2/kappa/law), from the
# same sweep that produced _LAM1_MEASURED above. Explicit kwargs win over the case.
CASES = {
    'limit_cycle': {'beta': 4.0},        # period-2 limit cycle (beta <= 7); class default
    'frequency_locked': {'beta': 8.0},   # frequency-locked (beta in [7.7, 8.5])
    'chaotic': {'beta': 12.0},           # chaotic (measured lambda1 = 161.0)
    'relaminarized': {'beta': 18.0},     # re-laminarizes to a period-3 limit cycle
}


# %% ==================================== RIJKE TUBE MODEL ============================================== %% #
class Rijke(Model):
    r"""Rijke tube — longitudinal thermoacoustic low-order model.

    The acoustic velocity and pressure perturbations are expanded on $N_m$
    Galerkin modes with wavenumbers $k_j = j\pi/L$,

    $$
    u'(x, t) = \sum_{j=1}^{N_m} \eta_j(t) \cos(k_j x), \qquad
    p'(x, t) = -\sum_{j=1}^{N_m} \mu_j(t) \sin(k_j x),
    $$

    giving the modal ODEs

    $$
    \dot{\eta}_j = \frac{k_j}{\bar\rho}\, \mu_j, \qquad
    \dot{\mu}_j = -k_j\, \bar\rho\, \bar{c}^2\, \eta_j
    - \frac{\bar{c}}{L}\, \zeta_j\, \mu_j + \dot{q}_j,
    \qquad \zeta_j = C_1\, j^2 + C_2\, \sqrt{j},
    $$

    where $\bar\rho$, $\bar{c}$ (and $\bar{u}$, $\bar{p}$, $\bar\gamma$ below) are
    fixed mean-flow properties, weight-averaged across the temperature jump at the
    flame location $x_f$, and $\zeta_j$ is the modal damping. The heat release is
    projected onto the modes as

    $$
    \dot{q}_j = -\frac{2 (\bar\gamma - 1)}{L} \sin(k_j x_f)\, \dot{q}'(x_f, t),
    $$

    with a gain–delay law relating $\dot{q}'$ to the (time-delayed) acoustic
    velocity at the flame, $u_f(t) \equiv u'(x_f, t - \tau)$: a square-root law
    (``law='sqrt'``)

    $$
    \dot{q}'(x_f, t) = \bar{p}\, \bar{u}\, \beta \left[
    \sqrt{\left| \tfrac{1}{3} + u_f(t) / \bar{u} \right|} - \sqrt{\tfrac{1}{3}}
    \right],
    $$

    or a saturating arctangent law (``law='tan'``)

    $$
    \dot{q}'(x_f, t) = \beta \sqrt{\beta / \kappa}\,
    \arctan\!\left( \sqrt{\beta / \kappa}\, u_f(t) \right).
    $$

    The delay $\tau$ is realized by advecting $u'(x_f, t)$ along an auxiliary
    field discretized with $N_c$ Chebyshev collocation points, and interpolating
    it at the point corresponding to the elapsed delay to obtain $u_f(t)$. The
    field spans the advection time $\tau_\mathrm{adv} = \max(\tau, 1.5 \times
    10^{-3})$, i.e. the delay, or the default delay if $\tau$ is shorter. A
    ``tau_adv`` keyword replaces the default delay in this formula. Unless
    ``Nc`` (or ``psi0``) is given, the field has
    $N_c = \max(10, \lceil 5000\,\tau_\mathrm{adv} \rceil)$ points, i.e. at
    least 5000 points per second of delay: with $N_c = 10$, a delay of
    $3 \times 10^{-3}$ changes the RMS of the acoustic modes by 20%. A coarser
    ``Nc`` warns, and `reset_model` refuses a delay that the line of the
    model cannot resolve. If $\tau$ is estimated (`init_ensemble`), the field
    spans $\tau_\mathrm{adv} = 10^{-2}$ with $N_c = 50$ points (or the larger
    ``Nc`` of the model), which holds the delay of every member up to
    $10^{-2}$; `init_ensemble` raises a `ValueError` if $\tau > 10^{-2}$.

    The estimable parameters are $\beta$, $\tau$, the damping coefficients $C_1$,
    $C_2$, and $\kappa$ (only active for ``law='tan'``). The observables are the
    pressure at ``Nq`` microphone locations.

    Four named regimes along the $\beta$ route are pre-tabulated in `CASES` and
    selected with ``case='...'``: ``'limit_cycle'`` (the class default, a period-2
    limit cycle), ``'frequency_locked'``, ``'chaotic'``, and ``'relaminarized'``
    (a period-3 limit cycle). Explicit keyword arguments override a case's values.

    The default integrator is `IVPIntegrator`. With `RK4Integrator`, the right-hand
    side takes one member at a time, and four substeps per `dt` are needed for an
    error of 0.04% after 20 steps (9% with one), e.g.
    ``model.integrator = RK4Integrator(model, substeps=4, vectorized=False)``.

    References
    ----------
    Nóvoa & Magri (2022). Real-time thermoacoustic data assimilation.
    *J. Fluid Mech.*, 948, A35. [DOI: 10.1017/jfm.2022.653](https://doi.org/10.1017/jfm.2022.653).
    """

    # name: str = 'Rijke'
    t_transient = .25
    t_CR = 0.02
    t_lyap = t_CR  # overwritten per instance with measured 1/lambda1(beta) when chaotic

    Nm = 10
    Nc = 10
    Nq = 6
    DELAY_LINE_DENSITY = 5000.    # Chebyshev points of the delay line per second of tau_adv (Nc = 50 over 1e-2)

    beta, tau = 4.0, 1.5E-3
    C1, C2 = 0.05, 0.01
    kappa = 1E5
    xf, L = 0.2, 1.
    law = 'sqrt'

    # --- Parameter and fixed parameter lists ---
    params = ['beta', 'tau', 'C1', 'C2', 'kappa']
    # xf enters the dynamics through cosomjxf, sinomjxf and meanFlow; as a fixed parameter, it enters the filename and
    # ntsa.respawn carries it, so that a respawned model places its microphones (x_mic) at the same xf
    fixed_params = ['cosomjxf', 'Dc', 'gc', 'jpiL', 'L',
                    'law', 'meanFlow', 'Nc', 'Nm', 'tau_adv', 'sinomjxf', 'xf']

    extra_print_params = ['law', 'Nm', 'Nc', 'xf', 'L']
    # dynamodels 0.6.0 wrote a length L != 1 as '_L{L}' in the filename, but derived the modes (jpiL, sinomjxf) and
    # the mean flow from L = 1: a new label keeps the datasets that it cached under those names from being loaded
    filename_labels = {'L': 'Ltube'}

    def __init__(self, **model_dict):

        case = model_dict.pop('case', None)
        if case is not None:
            if case not in CASES:
                raise ValueError(f"Unknown case '{case}'. Must be one of {list(CASES)}.")
            for key, val in CASES[case].items():
                model_dict.setdefault(key, val)  # explicit kwargs win over the case

        # The quantities derived below read these keywords, so they are set first (Model.__init__ sets the others)
        for key in ('Nm', 'Nc', 'Nq', 'xf', 'L', 'tau'):
            if key in model_dict:
                setattr(self, key, model_dict[key])

        # The delay line spans the delay tau, or a longer tau_adv given as a keyword (ntsa.respawn passes tau_adv), or
        # else the default delay if tau is shorter. Model.__init__ does not set tau_adv again from the keyword.
        self._tau_adv_given = model_dict.pop('tau_adv', None)
        self.tau_adv = self._delay_line_span(self.tau, self._tau_adv_given)
        # a longer span needs more points: Nc grows with tau_adv unless the user sizes the line (Nc, or psi0)
        needed = self._delay_line_points(self.tau_adv)
        if 'Nc' not in model_dict and 'psi0' not in model_dict:
            self.Nc = max(self.Nc, needed)
        elif self.Nc < needed:
            _warn(f'{type(self).__name__}: the delay line has Nc = {self.Nc} points over tau_adv = {self.tau_adv:g}, '
                  f'fewer than the {needed} that resolve it ({self.DELAY_LINE_DENSITY:g} per second); pass Nc={needed}.')

        if 'psi0' not in model_dict.keys():
            model_dict['psi0'] = .05 * np.hstack([np.ones(2 * self.Nm), np.zeros(self.Nc)])

        dt = model_dict.pop('dt', 1E-4)


        self.alpha_labels = dict(beta='$\\beta$', tau='$\\tau$', C1='$C_1$', C2='$C_2$', kappa='$\\kappa$')
        self.alpha_lims =  dict(beta=(0.01, 5), tau=(1E-6, self.tau_adv), C1=(0., 1.), C2=(0., 1.), kappa=(1E3, 1E8))


        # Chebyshev modes
        self.Dc, self.gc = Cheb(self.Nc, getg=True)

        # Microphone locations
        self.x_mic = np.linspace(self.xf, self.L, self.Nq + 1)[:-1]

        # Define modes frequency of each mode and sin cos etc
        jj = np.arange(1, self.Nm + 1)
        self.jpiL = jj * np.pi / self.L
        self.sinomjxf = np.sin(self.jpiL * self.xf)
        self.cosomjxf = np.cos(self.jpiL * self.xf)

        # Mean Flow Properties
        def weight_avg(y1, y2):
            return self.xf / self.L * y1 + (1. - self.xf / self.L) * y2

        self.meanFlow = dict(u=weight_avg(10, 11.1643), p=101300.,
                             gamma=1.4, T=weight_avg(300, 446.5282), R=287.1)
        self.meanFlow['rho'] = self.meanFlow['p'] / (self.meanFlow['R'] * self.meanFlow['T'])
        self.meanFlow['c'] = np.sqrt(self.meanFlow['gamma'] * self.meanFlow['R'] * self.meanFlow['T'])

        super().__init__(dt=dt, **model_dict)

        # measured 1/lambda1 at this beta (reset_model derives it again for a new beta)
        self.t_lyap = self.t_lyap_from_table(self.beta, _LAM1_MEASURED, Rijke.t_lyap)

        # Wave input_parameters ############################################################################################
        # c1: 347.2492    p1: 1.0131e+05      rho1: 1.1762    u1: 10          M1: 0.0288          T1: 300
        # c2: 423.6479    p2: 101300          rho2: 0.7902    u2: 11.1643     M2: 0.0264          T2: 446.5282
        # Tau: 0.0320     Td: 0.0038          Tu: 0.0012      R_in: -0.9970   R_out: -0.9970      Su: 0.9000
        # Q_bar: 5000     R_gas: 287.1000     gamma: 1.4000
        ##############################################################################################################

    @classmethod
    def _delay_line_span(cls, tau, tau_adv=None):
        """float: Advection time `tau_adv` of the delay line for a delay `tau` that is not estimated: the delay
        itself, or a longer span, which is the `tau_adv` keyword of the constructor if given, else the default delay.
        A `tau_adv` keyword shorter than `tau` gives way to `tau`: the forecast fails if `tau_adv` < `tau`."""
        return max(tau, cls.tau if tau_adv is None else tau_adv)

    @classmethod
    def _delay_line_points(cls, tau_adv):
        """int: Chebyshev points that resolve a delay line spanning `tau_adv`: DELAY_LINE_DENSITY per second of
        delay, and no fewer than the class default Nc."""
        return max(cls.Nc, int(np.ceil(round(cls.DELAY_LINE_DENSITY * tau_adv, 6))))

    def reset_derived(self, dt, **overrides):
        """See `Model.reset_derived`. Rijke derives the Lyapunov time `t_lyap` again from `beta` and, for a new
        `tau`, the span `tau_adv` of the delay line, as the constructor does, with the `tau_adv` keyword of the
        constructor if one was given."""
        self.t_lyap = self.t_lyap_from_table(self.beta, _LAM1_MEASURED, Rijke.t_lyap)
        if 'tau' in overrides:  # reset_model rejects an estimated tau, whose line spans 1e-2 (modify_settings)
            tau_adv = self._delay_line_span(self.tau, getattr(self, '_tau_adv_given', None))
            if self._delay_line_points(tau_adv) > self.Nc:   # the state keeps its Nc rows: a new model is needed
                raise ValueError(f'{type(self).__name__}: a delay tau = {self.tau:g} spans tau_adv = {tau_adv:g}, which '
                                 f'needs Nc >= {self._delay_line_points(tau_adv)} points on the delay line; the model '
                                 f'has Nc = {self.Nc}. Build a new model, {type(self).__name__}(tau={self.tau:g}).')
            self.tau_adv = tau_adv
            self._alpha_lims = {**self.alpha_lims, 'tau': (1E-6, self.tau_adv)}  # new: a failed reset restores the old
            self.set_fixed_params()

    def modify_settings(self):
        if 'tau' in self.est_alpha:
            if self.tau > 1E-2:
                raise ValueError(f'{type(self).__name__}: an estimated tau is held by a delay line that spans '
                                 f'tau_adv = 0.01 (Nc = 50), shorter than tau = {self.tau}.')
            extra_Nc = max(0, 50 - self.Nc)                  # a model with more than 50 points keeps them
            self.tau_adv, self.Nc = 1E-2, self.Nc + extra_Nc
            # the limits for tau follow tau_adv; a new dict, so that a failed init_ensemble restores the old one
            self._alpha_lims = {**self.alpha_lims, 'tau': (1E-6, self.tau_adv)}

            psi = self.current_state[:self.Nphi]    # the state, without the parameter rows of a previous ensemble

            new_psi = np.concatenate([psi,
                                      np.zeros((extra_Nc, psi.shape[-1]))], axis=0)

            # the internal re-assignment bypasses the setter, which warns the user against re-assigning psi0
            self._psi0 = np.mean(new_psi, axis=1, keepdims=True)

            self.Dc, self.gc = Cheb(self.Nc, getg=True)

            self.update_history(t=0., psi=self.psi0, reset=True)

            self.set_fixed_params()

    # _______________ Rijke specific properties and methods ________________ #
    @property
    def obs_labels(self):
        return [f"$p'(x = {x:.2f})$" for x in self.x_mic]

    @property
    def state_labels(self):
        lbls0 = [f"$\\eta_{j}$" for j in np.arange(self.Nm)]
        lbls1 = ["$\\dot{\\eta}$" + f"$_{j}$" for j in np.arange(self.Nm)]
        lbls2 = [f"$\\nu_{j}$" for j in np.arange(self.Nc)]
        return lbls0 + lbls1 + lbls2

    def get_observables(self, Nt=1, loc=None, **kwargs):
        if loc is None:
            loc = self.x_mic
        elif isinstance(loc, str) and loc == "all":
            loc = np.linspace(0, self.L, 100)[:-1]

        loc = np.expand_dims(loc, axis=1)
        om = np.array([self.jpiL])
        mu = self.hist[-Nt:, self.Nm:2 * self.Nm, :]

        # Compute acoustic pressure and velocity at locations
        p_mic = -np.dot(np.sin(np.dot(loc, om)), mu)
        p_mic = p_mic.transpose(1, 0, 2)
        if Nt == 1:
            p_mic = p_mic[0]
        return p_mic

    @staticmethod
    def time_derivative(t, psi,
                        C1, C2, beta, kappa, tau,
                        cosomjxf, Dc, gc, jpiL, L, law, meanFlow, Nc, Nm, tau_adv, sinomjxf, xf=None):
        r"""Time derivative of the Rijke tube governing equations (see class docstring).

        Parameters
        ----------
        t : float
            Current time.
        psi : ndarray
            Augmented state vector; the first ``2 * Nm + Nc`` entries are
            ``[eta (Nm,), mu (Nm,), v (Nc,)]``.
        C1, C2 : float
            Modal damping coefficients, $\zeta_j = C_1 j^2 + C_2 \sqrt{j}$.
        beta : float
            Heat-release intensity.
        kappa : float
            Saturation parameter used by the ``'tan'`` heat-release law.
        tau : float
            Time delay of the flame response.
        cosomjxf, sinomjxf : ndarray
            Precomputed $\cos(k_j x_f)$, $\sin(k_j x_f)$ for each mode $j$, used
            respectively to evaluate $u'(x_f, t)$ and to project the heat release
            onto the $\mu$ modes.
        Dc, gc : ndarray
            Chebyshev differentiation matrix and collocation points used to
            advect the delay line.
        jpiL : ndarray
            Modal wavenumbers $k_j = j\pi/L$.
        L : float
            Tube length.
        law : str
            Heat-release law, ``'sqrt'`` or ``'tan'``.
        meanFlow : dict
            Mean-flow properties at the flame ($\bar\rho$, $\bar u$, $\bar p$,
            $\bar c$, $\bar\gamma$, $\bar T$).
        Nc : int
            Number of Chebyshev modes discretizing the delay line.
        Nm : int
            Number of Galerkin modes.
        tau_adv : float
            Reference advection time spanned by the delay line.
        xf : float, optional
            Flame location. Not used here: it enters through `cosomjxf`,
            `sinomjxf` and `meanFlow`, which the constructor derives from it.
            It is a fixed parameter so that it enters the `filename`.

        Returns
        -------
        ndarray
            Concatenated time derivative of the augmented state vector.
        """
        eta, mu, v = psi[:Nm], psi[Nm: 2 * Nm], psi[2 * Nm: 2 * Nm + Nc]

        # Advection equation boundary conditions
        v2 = np.hstack((np.dot(eta, cosomjxf), v))

        # Evaluate u(t_interp-tau) i.e. velocity at the flame at t_interp - tau
        x_tau = tau / tau_adv
        if x_tau < 1:
            f = splrep(gc, v2)
            u_tau = splev(x_tau, f)
        elif x_tau == 1:  # if no tau estimation, bypass interpolation to speed up code
            u_tau = v2[-1]
        else:
            raise Exception(f"tau = {tau} can't_interp be larger than tau_adv = {tau_adv}")

        # Compute damping and heat release law
        zeta = C1 * (jpiL * L / np.pi) ** 2 + C2 * (jpiL * L / np.pi) ** .5

        MF = meanFlow  # Physical properties (read only)
        if law == 'sqrt':
            q_dot = MF['p'] * MF['u'] * beta * (
                    np.sqrt(abs(1. / 3 + u_tau / MF['u'])) - np.sqrt(1. / 3))  # [W/m2]=[m/s3]
        elif law == 'tan':
            q_dot = beta * np.sqrt(beta / kappa) * np.arctan(np.sqrt(beta / kappa) * u_tau)  # [m / s3]
        else:
            raise ValueError(f'Law "{law}" not defined')
        q_dot *= -2. * (MF['gamma'] - 1.) / L * sinomjxf  # [Pa/s]

        # governing equations
        deta_dt = jpiL / MF['rho'] * mu
        dmu_dt = - jpiL * MF['gamma'] * MF['p'] * eta - MF['c'] / L * zeta * mu + q_dot
        dv_dt = - 2. / tau_adv * np.dot(Dc, v2)

        return np.concatenate((deta_dt, dmu_dt, dv_dt[1:], np.zeros(len(psi) - (2 * Nm + Nc))))



    def visualize_spatiotemporal_hist(self, y_hist=None, t=None, nrows=None, averaged=False,
                                      reference_y=1.0, reference_t: float = 1.0, **kwargs):
        """
        Visualize the spatiotemporal evolution of the Rijke tube model in the physical space.
        """

        if y_hist is None:
            Nt = int(round(self.t_CR / self.dt))
            y_hist = self.get_observable_hist(loc="all", Nt=Nt)

        if t is None:
            t = self.hist_t[-len(y_hist):]      # the times of the plotted samples, not of the whole history

        (t,), t_lbl = normalized_time(reference_t, t)
        assert t is not None
        if reference_y != 1.0:
            y_hist = y_hist / reference_y


        # Set spatial ticks as multiples of L
        ticks = np.arange(5)* self.L/4
        # tick_labels = [r"$L/4$", r"$L/2$", r"$3L/4$",r"$L$"]

        if not averaged:
            if nrows is None:
                nrows = min(10, y_hist.shape[-1])

            fig = plt.figure(figsize=(10, 1.5 * nrows))
            axs = fig.subplots(nrows=nrows, sharey=True, sharex=True)
            if nrows == 1:
                axs = [axs]

            lim = np.max(abs(y_hist))
            for mi, ax in enumerate(axs):
                im = ax.imshow(y_hist[:, :, mi].T,
                            aspect='auto', origin='lower',
                            cmap='RdBu_r',
                            vmin=-lim, vmax=lim,
                            extent=[t[0], t[-1], 0, self.L])
                ax.set(ylabel="$x$")
                ax.set_yticks(ticks)
                # ax.set_yticklabels(tick_labels)
            fig.colorbar(im, ax=axs, orientation='vertical', shrink=1/nrows) #type: ignore


            axs[0].set(title=rf"Rijke spatiotemporal evolution $x_f={self.xf}$")
            axs[-1].set(xlabel=t_lbl)

        else:
            # Averaged ensemble visualization
            y_mean_hist = np.mean(y_hist, axis=-1)

            fig, axs = plt.subplots(nrows=2, figsize=(10, 6), sharex=True)

            # Mean evolution
            lim_mean = np.max(abs(y_mean_hist))
            im0 = axs[0].imshow(y_mean_hist.T,
                                aspect='auto', origin='lower',
                                cmap='RdBu_r', vmin=-lim_mean, vmax=lim_mean,
                                extent=[t[0], t[-1], 0, self.L])

            axs[0].set(title=rf"Rijke spatiotemporal evolution (mean and std) $x_f={self.xf}$")
            fig.colorbar(im0, ax=axs[0], orientation='vertical')
            # Deviation covariance evolution in percentage

            var_ensemble = np.var(y_hist, axis=-1, ddof=1).T            # (Nt, Nx)
            var_ensemble = np.sqrt(var_ensemble)                     # Standard deviation
            lim_dev = np.max(var_ensemble)
            im1 = axs[1].imshow(var_ensemble,  # Plot covariance of deviations
                                aspect='auto', origin='lower',
                                cmap='magma', vmin=0, vmax=lim_dev,
                                extent=[t[0], t[-1], 0, self.L])

            axs[1].set(xlabel=t_lbl)
            fig.colorbar(im1, ax=axs[1], orientation='vertical')


            for ax in axs:
                ax.set(yticks=ticks, ylabel="$x$")
                # ax.set_yticklabels(tick_labels)
