"""Smoke tests for the physical models + the package's torch-free guarantee."""
import sys

import numpy as np
import pytest

import dynamodels
from dynamodels.physical import KS, KS2D, Annular, Kuznetsov, Lorenz63, Lorenz96, Rijke, VdP


def test_torch_free_import():
    # the whole point of the split: importing the modelling core must not drag
    # in any ML stack
    assert 'torch' not in sys.modules, 'importing dynamodels pulled in torch'
    assert 'skopt' not in sys.modules, 'importing dynamodels pulled in scikit-optimize'
    assert dynamodels.__version__


def test_models_integrate_smoke():
    for cls, kwargs in [(Lorenz63, {}), (Lorenz96, dict(Nx=10)), (VdP, {}), (Kuznetsov, {}),
                        (Rijke, {}), (Annular, {}), (KS, {}),
                        (KS2D, dict(Nx=32, Ny=32, nu1=0.5, nu2=0.35, dt=0.1))]:
        model = cls(**kwargs)
        psi, t = model.time_integrate(Nt=10)
        assert psi.shape[0] == len(t) and np.all(np.isfinite(psi)), f'{cls.__name__} integration failed'
        model.update_history(psi, t)
        y = model.get_observable_hist()
        assert y.shape[1] == model.Nq, f'{cls.__name__} observables wrong shape'
        assert len(model.obs_labels) == model.Nq
        model.close()


def test_ks2d_cases():
    # defaults are the periodic regime; case= merges a named regime, and
    # explicit kwargs win over the case values
    m = KS2D()
    assert (m.nu1, m.nu2, m.Nx, m.Ny, m.dt) == (0.5, 0.2, 32, 32, 0.01)
    c = KS2D(case='chaotic')
    assert (c.nu1, c.Nx, c.t_transient, c.t_CR) == (0.1, 64, 40., 4.)
    assert c.Lhat.shape == (64, 64), 'case must be applied before the operator is built'
    o = KS2D(case='chaotic', Nx=128, Ny=128)
    assert o.Nx == 128 and o.nu1 == 0.1
    assert KS2D(case='travelling').dt == 0.1 and KS2D(case='travelling', dt=0.05).dt == 0.05   # as the table says
    with pytest.raises(ValueError):
        KS2D(case='nope')
    for mm in (m, c, o):
        mm.close()


def test_rijke_delay_longer_than_the_default():
    """The delay line spans a delay tau longer than the default 1.5e-3, given to the constructor or to reset_model,
    and keeps the default span for a shorter delay."""
    m = Rijke(tau=2e-3)
    assert m.tau_adv == m.governing_eqns_params['tau_adv'] == 2e-3 and m.alpha_lims['tau'] == (1e-6, 2e-3)
    psi = m.time_integrate(Nt=20)[0]
    assert np.all(np.isfinite(psi))
    r = Rijke()
    r.reset_model(tau=2e-3)
    assert r.tau_adv == r.governing_eqns_params['tau_adv'] == 2e-3 and r.alpha_lims['tau'] == (1e-6, 2e-3)
    assert np.array_equal(r.time_integrate(Nt=20)[0], psi)
    short = Rijke(tau=1e-3)
    r.reset_model(tau=1e-3)
    assert short.tau_adv == r.tau_adv == r.governing_eqns_params['tau_adv'] == 1.5e-3
    assert np.array_equal(r.time_integrate(Nt=20)[0], short.time_integrate(Nt=20)[0])
    for model in (m, r, short):
        model.close()


def test_rijke_delay_line_points_grow_with_the_delay():
    """Without Nc, the delay line has 5000 points per second of tau_adv, and no fewer than 10. A coarser Nc warns, and
    reset_model refuses a delay that the line of the model cannot resolve, leaving the model unchanged."""
    for tau, nc in ((1e-3, 10), (1.5e-3, 10), (2e-3, 10), (3e-3, 15), (5e-3, 25), (1e-2, 50)):
        m = Rijke(tau=tau)
        assert (m.Nc, m.Nphi, m.psi0.shape, m.Dc.shape) == (nc, 20 + nc, (20 + nc, 1), (nc + 1, nc + 1))
        m.close()
    with pytest.warns(UserWarning, match=r'Nc = 10 points over tau_adv = 0\.003, fewer than the 15'):
        coarse = Rijke(tau=3e-3, Nc=10)
    assert coarse.Nc == 10
    r = Rijke()
    with pytest.raises(ValueError, match=r'needs Nc >= 15 points on the delay line; the model has Nc = 10'):
        r.reset_model(tau=3e-3)
    assert (r.tau, r.tau_adv, r.Nc, r.alpha_lims['tau']) == (1.5e-3, 1.5e-3, 10, (1e-6, 1.5e-3))
    wide = Rijke(Nc=15)
    wide.reset_model(tau=3e-3)
    assert (wide.tau_adv, wide.Nc) == (3e-3, 15)
    for model in (coarse, r, wide):
        model.close()


def test_rijke_delay_line_converges():
    """At tau = 3e-3, the line of the default rule (Nc = 15) gives the statistics of a fine line (Nc = 40): the RMS of
    the acoustic modes over 0.2-0.4 s agrees within 2% (0.8%; with Nc = 10, it is 15% off)."""
    def rms(**kwargs):
        m = Rijke(**kwargs)
        m.t_transient = 0.
        eta = m.time_integrate(Nt=4000)[0][2000:, :m.Nm]
        m.close()
        return np.sqrt(np.mean(eta ** 2))
    default, fine = rms(tau=3e-3), rms(tau=3e-3, Nc=40)
    assert abs(default - fine) / fine < 0.02


def test_rijke_estimates_tau_with_more_than_50_points():
    """An estimated tau spans 1e-2 with at least 50 points: a model with more keeps them."""
    model = Rijke(Nc=60)
    model.t_transient = 1e-3
    model.init_ensemble(m=3, std_alpha={'tau': (1e-3, 2e-3)})
    assert (model.Nc, model.tau_adv, model.Nphi, model.psi0.shape) == (60, 1e-2, 80, (80, 1))
    assert np.all(np.isfinite(model.time_integrate(Nt=5)[0]))
    model.close()


def test_rijke_derives_its_tube_from_the_keywords():
    """Nm, Nc, Nq, xf and L size the modes, the delay line and the microphones, and place the flame."""
    m = Rijke(Nm=5, Nc=20, Nq=3, xf=0.3, L=2.)
    assert (m.Nphi, m.Dc.shape, m.gc.shape) == (2 * 5 + 20, (21, 21), (21,))
    np.testing.assert_allclose(m.jpiL, np.arange(1, 6) * np.pi / 2.)
    np.testing.assert_allclose(m.sinomjxf, np.sin(m.jpiL * 0.3))
    np.testing.assert_allclose(m.x_mic, [0.3, 0.3 + 1.7 / 3, 0.3 + 3.4 / 3])
    assert m.meanFlow['u'] == 0.15 * 10 + 0.85 * 11.1643
    psi, t = m.time_integrate(Nt=20)
    m.update_history(psi, t)
    assert np.all(np.isfinite(psi)) and m.get_observables().shape == (3, 1) and m.M.shape == (3, m.N)
    m.close()


def test_rijke_xf_keys_the_filename_and_the_respawn():
    """xf changes the dynamics, so it enters the filename, which keys the caches of create_dataset and of the truth of
    romda. A model rebuilt from alpha0 and fixed_params, as ntsa.respawn rebuilds it, keeps xf and its microphones."""
    default, moved = Rijke(), Rijke(xf=0.3)
    assert default.filename == 'Rijke_default' and moved.filename == 'Rijke_default_xf0.3'
    respawned = Rijke(psi0=moved.psi0[:, 0], dt=moved.dt,
                      **{**moved.alpha0, **{key: getattr(moved, key) for key in moved.fixed_params}})
    assert respawned.xf == 0.3 and respawned.filename == moved.filename
    np.testing.assert_array_equal(respawned.x_mic, moved.x_mic)
    for model in (moved, respawned):
        psi, t = model.time_integrate(Nt=20)
        model.update_history(psi, t)
    np.testing.assert_array_equal(respawned.get_observable_hist(), moved.get_observable_hist())
    for model in (default, moved, respawned):
        model.close()


def test_rijke_length_keys_the_filename_apart_from_dynamodels_0_6_0(tmp_path):
    """dynamodels 0.6.0 wrote a length L != 1 as '_L{L}' in the filename, but built the modes and the mean flow from
    L = 1, so the datasets that it cached under those names hold other dynamics. The label Ltube keeps create_dataset
    from loading them; the names of the default length do not change."""
    from dynamodels.utils import create_dataset, save_to_mat_file
    long = Rijke(L=1.2)
    assert long.filename == 'Rijke_default_Ltube1.2' and Rijke().filename == 'Rijke_default'
    assert Rijke(L=1.2, xf=0.3, beta=3.).filename == 'Rijke_beta3.0_Ltube1.2_xf0.3'
    stale = dict(clean_data=np.zeros((5, long.Nphi)), noisy_data=np.zeros((5, long.Nphi)), t=np.arange(5.), N_lyap=200)
    save_to_mat_file(str(tmp_path / 'Rijke_default_L1.2_Nlyap1_noise0.02_seed0'), stale)     # as 0.6.0 named it
    data, path = create_dataset(Rijke, str(tmp_path), num_lyap_times=1, L=1.2)
    assert path.endswith('Rijke_default_Ltube1.2_Nlyap1_noise0.02_seed0') and np.abs(data['clean_data']).max() > 0
    long.close()


def test_rijke_tau_adv_keyword():
    """A tau_adv keyword spans the delay line if it is longer than tau, and gives way to a longer tau, as when
    ntsa.respawn carries the tau_adv of a model into a sweep over tau. reset_model keeps it, as the constructor does."""
    long = Rijke(tau=1e-3, tau_adv=1e-2, Nc=50)
    assert long.tau_adv == long.governing_eqns_params['tau_adv'] == 1e-2
    long.reset_model(tau=2e-3)
    fresh = Rijke(tau=2e-3, tau_adv=1e-2, Nc=50)
    assert long.tau_adv == fresh.tau_adv == long.governing_eqns_params['tau_adv'] == 1e-2
    assert long.alpha_lims['tau'] == (1e-6, 1e-2)
    assert np.array_equal(long.time_integrate(Nt=20)[0], fresh.time_integrate(Nt=20)[0])
    swept = Rijke(tau=2e-3, tau_adv=Rijke.tau)
    assert swept.tau_adv == swept.governing_eqns_params['tau_adv'] == 2e-3
    assert np.all(np.isfinite(swept.time_integrate(Nt=20)[0]))
    for model in (long, fresh, swept):
        model.close()


def test_rijke_estimated_tau_longer_than_the_delay_line_raises():
    """The delay line of an estimated tau spans 1e-2: a longer tau raises at init_ensemble, not at the forecast."""
    model = Rijke(tau=2e-2)
    with pytest.raises(ValueError, match=r'tau_adv = 0\.01 \(Nc = 50\), shorter than tau = 0\.02'):
        model.init_ensemble(m=3, est_alpha=['tau'])
    assert (model.Nc, model.tau_adv, model.ensemble_cfg, model.hist.shape) == (100, 2e-2, False, (1, 120, 1))
    model.close()


def test_rijke_estimates_tau_after_an_ensemble_that_estimates_beta():
    """Estimating tau lengthens the delay line of the state rows only: the parameter row of a previous ensemble stays
    out of the new initial state, psi0, which keeps Nphi rows."""
    model = Rijke()
    model.t_transient = 1e-3
    model.init_ensemble(m=3, std_alpha={'beta': (3.5, 4.5)})
    state = model.current_state[:30].mean(axis=1)
    model.init_ensemble(m=3, std_alpha={'tau': (1e-3, 2e-3)})
    assert model.psi0.shape == (70, 1) == (model.Nphi, 1) and model.hist.shape == (1, 71, 3)
    np.testing.assert_allclose(model.psi0[:30, 0], state)
    assert not model.psi0[30:].any()
    model.init_ensemble(m=3, std_alpha={'tau': (1e-3, 2e-3)})
    assert model.psi0.shape == (70, 1) and model.hist.shape == (1, 71, 3)
    model.close()


def test_ks2d_estimable_nus():
    # nu1/nu2 are estimable params with bounds; per-member alphas get their own
    # ETDRK4 operators, matching independent single-nu runs from the same IC
    m = KS2D()
    assert m.alpha0 == dict(nu1=0.5, nu2=0.2)
    assert m.alpha_lims['nu1'] == (0.01, 1.0) and m.alpha_lims['nu2'] == (0.01, 1.0)
    u0 = m.psi0
    two = KS2D(psi0=np.hstack([u0, u0]))
    alphas = [dict(nu1=0.5, nu2=0.2), dict(nu1=0.5, nu2=0.35)]
    psi, _ = two.time_step(Nt=20, alpha=alphas)
    assert not np.allclose(psi[-1, :, 0], psi[-1, :, 1]), 'different nus must diverge'
    for k, al in enumerate(alphas):
        ref = KS2D(psi0=u0.copy(), **al)
        psi_ref, _ = ref.time_step(Nt=20)
        assert np.allclose(psi[:, :, k], psi_ref[:, :, 0]), f'member {k} deviates from its single-nu run'
        ref.close()
    # augmented ensemble: estimated-parameter rows ride through time_integrate
    e = KS2D(t_transient=1.)  # keep init_ensemble's transient run short
    e.init_ensemble(m=3, std_phi=0.1, est_alpha=['nu2'], std_alpha=0.1)
    psi, t = e.time_integrate(Nt=5)
    assert psi.shape[1] == e.Nphi + 1 and np.all(np.isfinite(psi))
    assert np.allclose(psi[-1, -1], psi[0, -1]), 'estimated nu2 row must be carried unchanged'
    for mm in (m, two, e):
        mm.close()


@pytest.mark.parametrize('cls, cases, override', [
    (Annular, dict(spinning=(30., 5.), standing=(0., 50.), mixed=(20., 18.)), dict(nu=99.)),
    (Rijke, dict(limit_cycle=(4.,), frequency_locked=(8.,), chaotic=(12.,), relaminarized=(18.,)), dict(beta=99.)),
], ids=['Annular', 'Rijke'])
def test_cases_set_their_parameters(cls, cases, override):
    """case= sets the parameters of a named regime, an explicit keyword wins over the case, and an unknown case
    raises."""
    names = ('nu', 'c2beta') if cls is Annular else ('beta',)
    for case, values in cases.items():
        m = cls(case=case)
        assert tuple(getattr(m, n) for n in names) == values
        m.close()
    case = next(iter(cases))
    o = cls(case=case, **override)
    assert tuple(getattr(o, n) for n in names) == tuple(override.get(n, v) for n, v in zip(names, cases[case]))
    o.close()
    with pytest.raises(ValueError):
        cls(case='nope')


def test_t_lyap_tables():
    # measured-lambda1 tables in the physical model files: instances get
    # t_lyap = 1/lambda1(sweep param) inside the chaotic range, class constants
    # and off-table configurations are untouched
    assert np.isclose(Lorenz63.t_lyap, 0.9056 ** -1), 'class access must stay the constant'
    ms = [Lorenz63(), Lorenz63(rho=10.),
          Lorenz96(Nx=10, F=8.), Lorenz96(Nx=10, F=4.8), Lorenz96(Nx=10, F=2.),
          Lorenz96(Nx=40, F=8.), Rijke(beta=12.), Rijke(beta=4.)]
    expect = [1 / 0.917, 0.9056 ** -1,
              1 / 1.184, None, 1.67 ** -1,
              1.67 ** -1, 1 / 161.0, 0.02]
    for m, e in zip(ms, expect):
        if e is None:  # F=4.8: log-interpolated between the F=4.6 and F=5 entries
            assert 1 / 0.058 < m.t_lyap < 1 / 0.0391, f'{m.name} t_lyap = {m.t_lyap}'
        else:
            assert np.isclose(m.t_lyap, e), f'{type(m).__name__} t_lyap = {m.t_lyap}, expected {e}'
        m.close()
    # Lorenz96 (Nx = 10) inside the chaotic range: a three-point table log-interpolated 0.26 at F = 6.5, measured 0.75
    assert abs(Lorenz96(Nx=10, F=6.5).t_lyap - 1 / 0.7488) < 0.03 / 0.7488
    assert abs(Lorenz96(Nx=10, F=5.5).t_lyap - 1 / 0.4832) < 0.03 / 0.4832


def test_lorenz63_parameters_are_bounded_below_by_zero():
    # without bounds an estimator never rejected a negative rho or beta, and the forecast blew up (romda,
    # Lorenz-63 example with inflation 1.05, seed 0: rho -119, beta 0.06, |y| up to 2e4)
    m = Lorenz63()
    assert m.alpha_lims == dict(rho=(0., None), sigma=(0., None), beta=(0., None))
    assert Lorenz63(rho=10.).alpha_lims == m.alpha_lims
    m.close()


def test_pickle_drops_live_pool():
    # pickling a mid-run model must not require close(): __getstate__ drops the
    # (unpicklable) live pool and the copy lazily re-creates one when needed
    import pickle
    import threading

    m = Lorenz63()
    psi, t = m.time_integrate(Nt=5)
    m.update_history(psi, t)
    m.integrator._pool = threading.Lock()  # stand-in for an unpicklable live pool
    m2 = pickle.loads(pickle.dumps(m))
    assert m2.integrator._pool is None
    assert np.allclose(m2.current_state, m.current_state)
    m.integrator._pool = None
    m.close()
    m2.close()


def test_ks_pickle_roundtrip(m=4):
    # KS caches its nonlinear operator, a bound method, in ETDRK4_f_terms. pickle rebuilds a
    # bound method as getattr(obj, func.__name__), which a name-mangled (double underscore)
    # method does not resolve, so unpickling raised AttributeError (copy() rebinds by object).
    import pickle

    model = KS(Nx=32, seed=1, initial_amplitude=1.)
    model.init_ensemble(m=m, std_phi=0.01)      # a single member: test_ks_pickle_of_dynamodels_0_6_0_loads
    psi, t = model.time_integrate(Nt=10)
    model.update_history(psi, t)
    clone = pickle.loads(pickle.dumps(model))
    assert clone.m == m
    np.testing.assert_array_equal(clone.hist, model.hist)
    np.testing.assert_array_equal(clone.hist_t, model.hist_t)
    # the cached operator must act on the clone, not on the pickled original
    assert clone.ETDRK4_f_terms['nonlinear_operator'].__self__ is clone
    pa, ta = model.time_integrate(Nt=10)
    pb, tb = clone.time_integrate(Nt=10)
    np.testing.assert_array_equal(pb, pa)
    np.testing.assert_array_equal(tb, ta)


def test_ks_pickle_of_dynamodels_0_6_0_loads():
    """dynamodels 0.6.0 cached the nonlinear operator of KS as a bound method named '__nonlinear_operator', which pickle
    rebuilds with getattr(model, '__nonlinear_operator'): an alias of the method resolves it."""
    import pickle
    import types

    model = KS(Nx=32, seed=1, initial_amplitude=1.)
    model.time_integrate(Nt=2)          # caches the operator
    terms = model.ETDRK4_f_terms
    old = types.FunctionType(KS._nonlinear_operator.__code__, KS._nonlinear_operator.__globals__,
                             '__nonlinear_operator')
    terms['nonlinear_operator'] = types.MethodType(old, model)      # as 0.6.0 cached it
    clone = pickle.loads(pickle.dumps(model))
    assert clone.ETDRK4_f_terms['nonlinear_operator'].__self__ is clone
    np.testing.assert_array_equal(clone.time_integrate(Nt=5)[0], model.time_integrate(Nt=5)[0])


def test_create_dataset(tmp_path):
    from dynamodels.utils import create_dataset
    data, path = create_dataset(Lorenz63, str(tmp_path), num_lyap_times=2, seed=1)
    assert data['clean_data'].shape == data['noisy_data'].shape
    assert data['clean_data'].shape[1] == 3
    assert len(data['t']) == len(data['clean_data'])
    assert not np.allclose(data['clean_data'], data['noisy_data'])
    # second call must hit the .mat cache, not re-integrate
    cached, path2 = create_dataset(Lorenz63, str(tmp_path), num_lyap_times=2, seed=1)
    assert path2 == path
    assert np.allclose(cached['clean_data'], data['clean_data'])
    # Nx must key the cache: a different structural size gets its own file
    d10, p10 = create_dataset(Lorenz96, str(tmp_path), num_lyap_times=2, Nx=10)
    assert p10 != path and d10['clean_data'].shape[1] == 10
    # a dt other than the default keys the cache; the default dt keeps the old name
    d2, p2 = create_dataset(Lorenz63, str(tmp_path), num_lyap_times=2, seed=1, dt=0.01)
    assert p2 != path and np.isclose(d2['t'][1] - d2['t'][0], 0.01)
    assert create_dataset(Lorenz63, str(tmp_path), num_lyap_times=2, seed=1, dt=Lorenz63().dt)[1] == path


def test_ks_etdrk4_matches_reference_integration():
    # regression for the pre-0.3.2 stepper, which used f-coefficients in the RK
    # stages and divided the final combination by 6 -- first-order consistent
    # with u_t = L u + N(u)/6 (a 6x-amplitude rescale of KS), 7% off a reference
    # integration by t = 0.5. The standard Kassam-Trefethen scheme must track an
    # integrating-factor RK4 reference at fine step to high accuracy.
    dt, L, Nx, Nt = 0.005, 22.0, 48, 100
    m = KS(Nx=Nx, dt=dt, L=L, seed=0, initial_amplitude=1.0)
    k = m.k
    Lhat = (k**2 - k**4)[:, None]

    def Nrhs(u_hat):
        u = np.fft.irfft(u_hat, axis=0)
        return -0.5 * (1j * k[:, None]) * np.fft.rfft(u**2, axis=0)

    psi, _ = m.time_integrate(Nt=Nt)
    u_dm = psi[-1]

    sub = 100
    h = dt / sub
    E1, Eh = np.exp(h * Lhat), np.exp(h / 2 * Lhat)
    u = m.psi0.copy()
    for _ in range(Nt * sub):
        k1 = Nrhs(u)
        k2 = Nrhs(Eh * (u + h / 2 * k1))
        k3 = Nrhs(Eh * u + h / 2 * k2)
        k4 = Nrhs(E1 * u + h * Eh * k3)
        u = E1 * u + h / 6 * (E1 * k1 + 2 * Eh * (k2 + k3) + k4)

    rel = np.linalg.norm(u_dm - u) / np.linalg.norm(u)
    # ~5e-5 is the scheme's genuine truncation error at this dt with an O(1)
    # rough IC; the pre-0.3.2 scheme sat at ~7e-2 regardless of dt.
    assert rel < 1e-3, f'KS ETDRK4 deviates from reference integration: rel err {rel:.2e}'


def _phi_closed_forms(z, dt):
    """Closed-form ETDRK4 coefficients (Q, f1, f2, f3) at z = dt*L, in the file's convention."""
    ez = np.exp(z)
    return (dt * (np.exp(z / 2) - 1) / z,
            dt * (-4 - z + ez * (4 - 3 * z + z**2)) / z**3,
            dt * (2 + z + ez * (z - 2)) / z**3,
            dt * (-4 - 3 * z - z**2 + ez * (4 - z)) / z**3)


def test_ks_etdrk4_coefficients_exact_for_every_mode(monkeypatch):
    # A contour of radius 15 around the origin was wrong for modes with |dt*L| near or
    # beyond 15. The per-mode coefficients must match the closed forms at any z, and on
    # stiff cases where most modes lie far out on the negative real axis.
    z = np.array([-1.0, -20.0, 5.0, 20.0])
    m = KS(Nx=8, dt=1.0)
    monkeypatch.setattr(KS, '_KS__linear_operator', property(lambda self: z[:, None]))
    m.ETDRK4_f_terms = None
    cases = [(z[:, None], 1.0, m.ETDRK4_f_terms)]
    monkeypatch.undo()
    for kw in (dict(Nx=128, dt=0.05, L=20 * np.pi, nu=1.0),        # chaotic
               dict(Nx=128, dt=0.1, L=2 * np.pi, nu=16 / 71)):     # quasi-periodic
        m = KS(**kw)
        zk = m.dt * (m.k**2 - m.nu * m.k**4)[:, None]
        keep = np.abs(zk[:, 0]) > 0.1            # the closed forms cancel badly near z = 0
        cases.append((zk[keep], m.dt, {n: c[keep] for n, c in m.ETDRK4_f_terms.items() if n != 'nonlinear_operator'}))
    for zk, dt, terms in cases:
        for name, ref in zip(('Q', 'f1', 'f2', 'f3'), _phi_closed_forms(zk, dt)):
            assert terms[name].shape == ref.shape and terms[name].dtype == np.float64
            np.testing.assert_allclose(terms[name], ref, rtol=1e-10, atol=0, err_msg=name)


def test_ks_dt_honored_and_param_roundtrip():
    # dt used to be silently replaced by the 0.25 default at the Model level
    m = KS(Nx=64, dt=0.1, nu=0.08)
    assert m.dt == 0.1
    _, t = m.time_integrate(Nt=5)
    assert np.isclose(t[1] - t[0], 0.1)
    # nu alone nondimensionalizes: the domain absorbs nu and the stored operator
    # is the nu = 1 one, so (Nx, nu, L) keeps describing what was integrated.
    assert m.nu == 1.0 and m.L == pytest.approx(2 * np.pi / np.sqrt(0.08))
    # (Nx, nu, L) are fixed_params so a respawn-style rebuild is bit-faithful
    m2 = KS(Nx=64, dt=0.1, nu=m.nu, L=m.L, psi0=m.psi0.copy())
    pa, _ = m.time_step(Nt=50)
    pb, _ = m2.time_step(Nt=50)
    assert np.allclose(pa, pb)


def test_ks_two_parameter_form_honors_both_nu_and_L():
    # Regression: nu used to be silently forced to 1 whenever L was given, so an
    # independent (visc, Lx) pair was inexpressible. Both must now survive, and the
    # linear operator must be the general alpha^2 - nu alpha^4.
    Nx, Lx, visc, dt = 64, 20 * np.pi, 0.37, 0.01
    m = KS(Nx=Nx, dt=dt, L=Lx, nu=visc)
    assert m.nu == visc and m.L == Lx

    alpha = 2 * np.pi * np.arange(Nx // 2 + 1) / Lx
    np.testing.assert_allclose(m.k, alpha, rtol=0, atol=1e-12)
    # E = exp(dt * Lhat) is the exact exponential of the linear operator, so it
    # exposes the operator the ETDRK4 coefficients were rebuilt from.
    expected = np.exp(dt * (alpha**2 - visc * alpha**4))[:, None]
    np.testing.assert_allclose(m.ETDRK4_f_terms['E'], expected, rtol=1e-14, atol=0)

    # The single-parameter defaults keep their nu = 1 operator
    m_L = KS(Nx=Nx, dt=dt, L=Lx)
    assert m_L.nu == 1.0
    np.testing.assert_allclose(m_L.ETDRK4_f_terms['E'],
                               np.exp(dt * (alpha**2 - alpha**4))[:, None], rtol=1e-14, atol=0)


def test_ks_two_parameter_form_matches_rescaled_construction():
    # (visc, Lx) and the old nu = 1 rescaling describe the SAME physical system:
    #   v(x', t') = sqrt(visc) u(x, t),  x = sqrt(visc) x',  t = visc t'
    # so KS(Nx, L=Lx, nu=visc, dt=dt) and KS(Nx, L=Lx/sqrt(visc), dt=dt/visc) must
    # agree after u = v / sqrt(visc) (and t = visc t').
    # The qlROM ks1d quasi-periodic parameters. dt is finer than the case's own 0.1
    # on purpose: the two constructions differ only by floating-point roundoff, and
    # this system amplifies a 1e-15 perturbation to O(1) within t ~ 30 (verified with
    # a perturbed IC on a SINGLE construction), so the comparison horizon has to stay
    # inside the roundoff-dominated regime for the equivalence itself to be visible.
    Nx, Lx, visc, dt, Nt = 128, 2 * np.pi, 16 / 71, 0.02, 300
    s = np.sqrt(visc)
    u0 = np.cos(Lx * np.arange(Nx) / Nx)

    direct = KS(Nx=Nx, dt=dt, L=Lx, nu=visc, psi0=np.fft.rfft(u0)[:, None])
    rescaled = KS(Nx=Nx, dt=dt / visc, L=Lx / s, psi0=np.fft.rfft(s * u0)[:, None])

    assert direct.dt == dt and rescaled.dt == dt / visc

    pa, ta = direct.time_step(Nt=Nt)
    pb, tb = rescaled.time_step(Nt=Nt)

    ua = KS.fourier_to_physical(pa)[:, :, 0]
    ub = KS.fourier_to_physical(pb)[:, :, 0] / s
    err = np.max(np.abs(ua - ub)) / np.max(np.abs(ua))
    assert err < 1e-10, f'rescaling equivalence broken: rel err {err:.2e}'
    # time also maps: t = visc * t' (the stamps themselves are rounded to
    # precision_t by Model, so compare the exact steps they are built from)
    assert visc * rescaled.dt == pytest.approx(direct.dt, rel=1e-14)
    assert len(ta) == len(tb) == Nt + 1


def test_lorenz96_time_derivative_column_wise():
    """An ensemble (N, m) gives each column its own derivative, with one forcing per column, and the parameter
    rows past Nx a zero derivative, as a state (N,) does."""
    rng = np.random.default_rng(0)
    Nx, m = 10, 4
    psi = rng.standard_normal((Nx + 1, m))
    F = np.array([2., 5., 8., 10.])
    dx = Lorenz96.time_derivative(0., psi, Nx, F)
    assert dx.shape == psi.shape
    for j in range(m):
        np.testing.assert_array_equal(dx[:, j], Lorenz96.time_derivative(0., psi[:, j], Nx, F[j]))
    np.testing.assert_array_equal(dx[Nx:], 0.)
    np.testing.assert_array_equal(Lorenz96.time_derivative(0., psi[:Nx], Nx, 8.)[:, 1],
                                  Lorenz96.time_derivative(0., psi[:Nx, 1], Nx, 8.))


def _rk4(rhs, x, dt, h):
    """The classical RK4 written out by hand: one step of dt (h=None) or round(dt / h) steps of h."""
    step = dt if h is None else h
    for _ in range(1 if h is None else int(round(dt / h))):
        k1 = rhs(x)
        k2 = rhs(x + 0.5 * step * k1)
        k3 = rhs(x + 0.5 * step * k2)
        x = x + step / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(x + step * k3))
    return x


@pytest.mark.parametrize('h', [None, 0.01])
def test_lorenz96_rk4_step_matches_the_scheme(h):
    """`rk4_step` is the classical RK4 on the periodic ring, written out by hand, to round-off."""
    rng = np.random.default_rng(1)
    x0 = 8. + rng.standard_normal((10, 3))
    F, dt = np.array([4., 6., 8.]), 0.05

    def rhs(v):
        return (np.roll(v, -1, 0) - np.roll(v, 2, 0)) * np.roll(v, 1, 0) - v + F

    x = _rk4(rhs, x0, dt, h)
    out = Lorenz96.rk4_step(x0, dt, F=F, h=h)
    np.testing.assert_allclose(out, x, rtol=0., atol=1e-13)
    np.testing.assert_allclose(Lorenz96.rk4_step(x0[:, 0], dt, F=F[0], h=h), out[:, 0], rtol=0., atol=1e-13)


@pytest.mark.parametrize('h', [None, 0.002])
def test_lorenz63_rk4_step_matches_the_scheme(h):
    """`rk4_step` is the classical RK4 of Lorenz-63, written out by hand, bit for bit, with rho per column."""
    rng = np.random.default_rng(2)
    x0 = np.array([1., 1., 20.])[:, None] + rng.standard_normal((3, 4))
    rho, dt = np.array([20., 28., 32., 40.]), 0.01

    def rhs(v):
        return np.stack([10. * (v[1] - v[0]), v[0] * (rho - v[2]) - v[1], v[0] * v[1] - 8. / 3. * v[2]])

    x = _rk4(rhs, x0, dt, h)
    out = Lorenz63.rk4_step(x0, dt, rho=rho, h=h)
    np.testing.assert_array_equal(out, x)
    np.testing.assert_array_equal(Lorenz63.rk4_step(x0[:, 0], dt, rho=rho[0], h=h), out[:, 0])


def _annular_ensemble(integrator_class=None, est_alpha=('nu', 'c2beta')):
    kw = {} if integrator_class is None else dict(integrator_class=integrator_class)
    model = Annular(case='mixed', **kw)
    model.t_transient = 0.01        # the 0.5 s transient of init_ensemble would take 4 s with RK4
    model.update_history(*model.time_integrate(int(Annular.t_CR / model.dt)))
    np.random.seed(0)
    model.init_ensemble(m=4, std_phi=0.1, std_alpha=0.05, est_alpha=list(est_alpha))
    return model


def test_annular_dt_is_the_exact_sampling_interval():
    model = Annular()
    assert model.dt == 1 / 51200
    model.update_history(*model.time_integrate(5120))
    assert model.current_time == 0.1


def test_annular_rk4_integrator():
    from scipy.integrate import solve_ivp

    from dynamodels.integrator import RK4Integrator

    model = _annular_ensemble(RK4Integrator)
    assert isinstance(model.integrator, RK4Integrator)
    psi0, t0, alphas, Nt = model.current_state.copy(), model.current_time, model.get_alpha(), 2048
    psi, t = model.time_integrate(Nt)
    assert psi.shape == (Nt, 6, 4)
    np.testing.assert_allclose(t, t0 + np.arange(1, Nt + 1) / 51200, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(psi[:, 4:], np.broadcast_to(psi0[4:], psi[:, 4:].shape))   # parameters constant
    tt = t0 + np.arange(Nt + 1) / 51200
    for j in (0, 3):        # each member with its own parameters, at fourth order with dt = 1/51200 s
        ref = solve_ivp(lambda s, y: Annular.time_derivative(s, y, **alphas[j]), tt[[0, -1]], psi0[:4, j],
                        t_eval=tt, method='DOP853', rtol=1e-12, atol=1e-10).y.T[1:]
        assert np.abs(psi[:, [0, 2], j] - ref[:, [0, 2]]).max() < 1e-3 * np.abs(ref[:, [0, 2]]).max()
    model.reset_model(kappa=1.5e-4)
    assert isinstance(model.integrator, RK4Integrator)


def test_rk4_integrator_averaged_keeps_the_deviations():
    from dynamodels.integrator import RK4Integrator

    model = _annular_ensemble(RK4Integrator)
    psi0 = model.current_state.copy()
    psi, _ = model.time_integrate(100, averaged=True)
    dev = psi - psi.mean(axis=-1, keepdims=True)
    np.testing.assert_allclose(dev[-1], psi0 - psi0.mean(axis=-1, keepdims=True), atol=1e-9)


def test_ivp_forecast_does_not_depend_on_the_estimated_parameters():
    # only the physical rows are integrated: the constant rows of est_alpha would enter the error norm of RK45
    aug = _annular_ensemble(est_alpha=('nu', 'c2beta'))
    psi0, alphas = aug.current_state.copy(), aug.get_alpha()
    psi, _ = aug.time_integrate(500)
    aug.close()
    for j in (0, 3):    # each member as a single model with its parameters and no estimated parameters
        single = Annular(case='mixed', psi0=psi0[:4, j], nu=alphas[j]['nu'], c2beta=alphas[j]['c2beta'])
        one, _ = single.time_integrate(500)
        np.testing.assert_allclose(psi[:, :4, j], one[:, :, 0], rtol=0, atol=1e-8 * np.abs(one).max())


def test_vdp_unknown_law_raises():
    with pytest.raises(ValueError, match='unknown law'):
        VdP(law='Cubic').time_integrate(2)


def test_ks_observables_at_given_indices():
    model = KS()
    loc = np.array([0, 5])
    np.testing.assert_allclose(model.get_observables(loc=loc), model.get_observables(loc='all')[loc])


@pytest.mark.parametrize('make', [lambda: KS(Nx=32, seed=1), lambda: KS2D(Nx=16, Ny=16, nu1=0.5, nu2=0.35, dt=0.1)],
                         ids=['KS', 'KS2D'])
def test_discrete_averaged_forecast_keeps_the_deviations(make):
    """averaged=True reaches time_step: the mean is integrated and each member keeps its deviation from it."""
    model = make()
    model.t_transient = 0.
    model.init_ensemble(m=3, std_phi=0.1)
    psi0 = model.current_state.copy()
    psi, _ = model.time_integrate(Nt=5, averaged=True)
    np.testing.assert_allclose(psi - psi.mean(axis=-1, keepdims=True), np.broadcast_to(
        psi0 - psi0.mean(axis=-1, keepdims=True), psi.shape), atol=1e-12)
    assert not np.allclose(psi, model.time_integrate(Nt=5)[0])     # differs from the member-by-member forecast


@pytest.mark.parametrize('cls, kwargs', [(Lorenz63, {}), (Lorenz96, dict(Nx=10)), (VdP, {}), (Kuznetsov, {}),
                                         (Rijke, {})], ids=['Lorenz63', 'Lorenz96', 'VdP', 'Kuznetsov', 'Rijke'])
def test_continuous_models_take_the_rk4_integrator(cls, kwargs):
    """integrator_class reaches Model; RK4 at the default dt follows a tight solve_ivp of each member."""
    from scipy.integrate import solve_ivp

    from dynamodels.integrator import RK4Integrator

    model = cls(integrator_class=RK4Integrator, **kwargs)
    assert isinstance(model.integrator, RK4Integrator)
    if cls is Rijke:        # one member at a time (a spline of the delayed velocity); 4 substeps: 9% off with 1
        model.integrator = RK4Integrator(model, substeps=4, vectorized=False)
    model.t_transient = 0.
    model.init_ensemble(m=2, std_phi=0.1)
    psi0, alpha, Nt = model.current_state.copy(), model.get_alpha(), 20
    psi, t = model.time_integrate(Nt)
    tt = np.concatenate([[model.current_time], t])
    for j in range(2):
        ref = solve_ivp(lambda s, y: np.asarray(model.time_derivative(s, y, **alpha[j], **model.governing_eqns_params)),
                        tt[[0, -1]], psi0[:, j], t_eval=tt, method='DOP853', rtol=1e-12, atol=1e-12).y.T[1:]
        np.testing.assert_allclose(psi[:, :, j], ref, rtol=0, atol=1e-3 * np.abs(ref).max())   # RK4 truncation


def test_annular_mode_observables_have_the_shape_of_the_pressures():
    model = Annular()
    model.update_history(*model.time_integrate(3))
    assert model.get_observables(measure_modes=True).shape == (2, 1)
    assert model.get_observables(Nt=3, measure_modes=True).shape == (3, 2, 1)
    assert model.get_observables().shape == (4, 1)


def test_rk4_checks_vectorization_substeps_and_divergence():
    from types import SimpleNamespace

    from dynamodels.integrator import RK4Integrator
    model = Lorenz63()
    model.init_ensemble(m=4, std_phi=0.1, std_alpha={'rho': [26., 30.]})
    state = np.array(model.current_state)
    model.integrator = RK4Integrator(model)
    psi = model.time_integrate(20)[0]
    for kwargs, rtol in (({'vectorized': False}, 1e-12), ({'substeps': 2}, None)):
        model.update_history(psi=state[np.newaxis], t=np.array([0.]), reset=True)
        model.integrator = RK4Integrator(model, **kwargs)
        other = model.time_integrate(20)[0]
        if rtol:        # member by member: the same forecast
            np.testing.assert_allclose(other, psi, rtol=rtol)
        else:           # two half steps differ from one step by the error of the scheme
            assert 0. < np.abs(other - psi).max() < 1e-2
    with pytest.raises(ValueError, match='substeps'):
        RK4Integrator(model, substeps=0)
    model.update_history(psi=np.full((1,) + state.shape, 1e3), t=np.array([0.]), reset=True)
    model.integrator = RK4Integrator(model)
    with np.errstate(over='ignore', invalid='ignore'), \
            pytest.raises(RuntimeError, match=r'member\(s\) \[0, 1, 2, 3\] is not finite'):
        model.integrator.advance_ensemble(Nt=20)   # dt = 0.02 at 1e3: the state blows up
    model.update_history(psi=np.full((1,) + state.shape, np.nan), t=np.array([0.]), reset=True)
    with pytest.raises(ValueError, match='not finite'):
        model.integrator.advance_ensemble(Nt=1)
    model.close()

    def scalar_only(t, psi, a):
        return [-a * float(psi[0])]                    # float() fails on the array of the members
    toy = SimpleNamespace(time_derivative=scalar_only, current_state=np.ones((1, 3)), current_time=0., dt=0.1,
                          precision_t=3, Nphi=1, alpha0=dict(a=1.), governing_eqns_params={})
    with pytest.raises(TypeError, match='vectorized=False'):
        RK4Integrator(toy).advance_ensemble(Nt=2)
    psi, t = RK4Integrator(toy, vectorized=False).advance_ensemble(Nt=2)
    np.testing.assert_allclose(psi[-1, 0], np.exp(-0.2), rtol=1e-5)
