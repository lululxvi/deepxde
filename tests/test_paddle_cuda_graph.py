"""Unit and integration tests for PaddlePaddle CUDA Graph support in DeepXDE."""

import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

os.environ.setdefault("DDE_BACKEND", "paddle")

import deepxde as dde  # noqa: E402

if dde.backend.backend_name != "paddle":
    pytest.skip("PaddlePaddle backend required", allow_module_level=True)

import paddle  # noqa: E402
from deepxde.backend.paddle import cuda_graph as cg  # noqa: E402

pytestmark = pytest.mark.skipif(
    not cg.is_cuda_graph_available(),
    reason="CUDA Graph requires PaddlePaddle with an active CUDA GPU",
)


@pytest.fixture(autouse=True)
def _reset_cuda_graph_flag():
    prev = dde.config.cuda_graph
    yield
    dde.config.cuda_graph = prev


def _flat_params(model):
    tensors = list(model.net.parameters()) + list(model.external_trainable_variables)
    return np.concatenate([t.numpy().ravel() for t in tensors])


# --------------------------------------------------------------------------- #
# Unit tests for static buffer helpers
# --------------------------------------------------------------------------- #
def test_static_tensor_helpers():
    place = cg._get_cuda_place()
    assert place is not None
    assert cg._to_static_tensor(None, place=place) is None

    # Single ndarray with stop_gradient=False + non-contiguous & negative stride copies
    arr = np.arange(12, dtype=np.float32).reshape(6, 2)
    static = cg._to_static_tensor(arr, stop_gradient=False, place=place)
    ptr0 = static.data_ptr()
    assert not static.stop_gradient

    arr_f = np.asfortranarray(arr * 2 + 1)
    cg._copy_to_static(static, arr_f)
    assert static.data_ptr() == ptr0
    np.testing.assert_allclose(static.numpy(), arr_f)

    arr_neg = arr[::-1]
    cg._copy_to_static(static, arr_neg)
    assert static.data_ptr() == ptr0
    np.testing.assert_allclose(static.numpy(), arr_neg)

    # Tuple of arrays (DeepONet-style)
    tup = (np.ones((4, 3), dtype=np.float32), np.zeros((5, 2), dtype=np.float32))
    static_tup = cg._to_static_tensor(tup, stop_gradient=False, place=place)
    ptrs = tuple(t.data_ptr() for t in static_tup)
    tup2 = (np.full((4, 3), 7.0, dtype=np.float32), np.full((5, 2), -2.0, dtype=np.float32))
    cg._copy_to_static(static_tup, tup2)
    assert tuple(t.data_ptr() for t in static_tup) == ptrs
    np.testing.assert_allclose(static_tup[0].numpy(), tup2[0])
    np.testing.assert_allclose(static_tup[1].numpy(), tup2[1])

    # List of arrays (MfFunc/MfDataSet-style)
    y_list = [np.ones((5, 1), dtype=np.float32), np.full((5, 1), 2.0, dtype=np.float32)]
    static_list = cg._to_static_tensor(y_list, stop_gradient=True, place=place)
    ptr_l = static_list.data_ptr()
    y_list2 = [np.full((5, 1), 3.0, dtype=np.float32), np.full((5, 1), 4.0, dtype=np.float32)]
    cg._copy_to_static(static_list, y_list2)
    assert static_list.data_ptr() == ptr_l
    np.testing.assert_allclose(static_list.numpy(), np.asarray(y_list2))

    # Tensor source (CPU and GPU)
    cpu_t = paddle.to_tensor(np.full((6, 2), 9.0, dtype=np.float32), place=paddle.CPUPlace())
    cg._copy_to_static(static, cpu_t)
    assert static.data_ptr() == ptr0
    np.testing.assert_allclose(static.numpy(), 9.0)


# --------------------------------------------------------------------------- #
# Config API and env var
# --------------------------------------------------------------------------- #
def test_config_enable_disable_cuda_graph():
    dde.config.disable_cuda_graph()
    assert dde.config.cuda_graph is False
    dde.config.enable_cuda_graph()
    assert dde.config.cuda_graph is True
    dde.config.enable_cuda_graph(False)
    assert dde.config.cuda_graph is False


def test_env_var_dde_cuda_graph():
    env = os.environ.copy()
    env["DDE_BACKEND"] = "paddle"
    env["DDE_CUDA_GRAPH"] = "1"
    env["PYTHONPATH"] = f"{os.path.dirname(os.path.dirname(__file__))}:{env.get('PYTHONPATH', '')}"
    out = subprocess.check_output(
        [sys.executable, "-c", "import deepxde as dde; print(dde.config.cuda_graph)"],
        env=env,
        text=True,
    )
    assert out.strip().splitlines()[-1] == "True"


def test_startup_cuda_graph_recommendation_message():
    repo_root = os.path.dirname(os.path.dirname(__file__))

    def _run_import(extra_env):
        env = os.environ.copy()
        env.pop("DDE_CUDA_GRAPH", None)
        env["DDE_BACKEND"] = "paddle"
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}"
        env.update(extra_env)
        return subprocess.run(
            [sys.executable, "-c", "import deepxde as dde; print(dde.config.cuda_graph)"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

    # 1) Unset on CUDA GPU -> prints recommendation tip with leading blank line, cuda_graph stays False
    p_unset = _run_import({})
    assert p_unset.stdout.strip().splitlines()[-1] == "False"
    assert "\n\nCUDA Graph is available for backend PaddlePaddle" in p_unset.stderr
    assert "latest PaddlePaddle" in p_unset.stderr
    assert "DDE_CUDA_GRAPH=1" in p_unset.stderr
    assert "dde.config.enable_cuda_graph()" in p_unset.stderr
    assert "\033[" not in p_unset.stderr  # non-TTY pipe stays plain text

    # 1b) Color output enabled via FORCE_COLOR=1 (or TTY), suppressed by NO_COLOR=1
    p_color = _run_import({"FORCE_COLOR": "1"})
    assert "\n\n\033[1;33mCUDA Graph is available for backend PaddlePaddle" in p_color.stderr
    assert "\033[0m" in p_color.stderr
    p_nocolor = _run_import({"FORCE_COLOR": "1", "NO_COLOR": "1"})
    assert "\033[" not in p_nocolor.stderr

    # 2) Explicitly disabled (DDE_CUDA_GRAPH=0) -> stays silent
    p_off = _run_import({"DDE_CUDA_GRAPH": "0"})
    assert p_off.stdout.strip().splitlines()[-1] == "False"
    assert "CUDA Graph is available" not in p_off.stderr
    assert "Enable CUDA Graph" not in p_off.stderr

    # 3) Explicitly enabled (DDE_CUDA_GRAPH=1) -> prints enabled message, not tip
    p_on = _run_import({"DDE_CUDA_GRAPH": "1"})
    assert p_on.stdout.strip().splitlines()[-1] == "True"
    assert "Enable CUDA Graph for backend PaddlePaddle." in p_on.stderr
    assert "CUDA Graph is available" not in p_on.stderr

    # 4) CPU-only Paddle -> does not recommend CUDA Graph, and warns if DDE_CUDA_GRAPH=1
    env_cpu = os.environ.copy()
    env_cpu.pop("DDE_CUDA_GRAPH", None)
    env_cpu["DDE_BACKEND"] = "paddle"
    env_cpu["PYTHONPATH"] = f"{repo_root}:{env_cpu.get('PYTHONPATH', '')}"
    cpu_code = (
        "import paddle; "
        "paddle.device.is_compiled_with_cuda = lambda: False; "
        "import deepxde as dde; "
        "print(dde.config.cuda_graph)"
    )
    p_cpu = subprocess.run(
        [sys.executable, "-c", cpu_code],
        env=env_cpu,
        capture_output=True,
        text=True,
        check=True,
    )
    assert p_cpu.stdout.strip().splitlines()[-1] == "False"
    assert "CUDA Graph is available" not in p_cpu.stderr

    env_cpu_on = dict(env_cpu, DDE_CUDA_GRAPH="1")
    p_cpu_on = subprocess.run(
        [sys.executable, "-c", cpu_code],
        env=env_cpu_on,
        capture_output=True,
        text=True,
        check=True,
    )
    assert p_cpu_on.stdout.strip().splitlines()[-1] == "False"
    assert "falling back to eager execution" in p_cpu_on.stderr


# --------------------------------------------------------------------------- #
# Core PINN numerical parity (Allen-Cahn + Burgers + L-BFGS handoff)
# --------------------------------------------------------------------------- #
def _build_allen_cahn():
    geom = dde.geometry.Interval(-1, 1)
    timedomain = dde.geometry.TimeDomain(0, 1)
    geomtime = dde.geometry.GeometryXTime(geom, timedomain)

    def pde(x, y):
        dy_t = dde.grad.jacobian(y, x, i=0, j=1)
        dy_xx = dde.grad.hessian(y, x, i=0, j=0)
        return dy_t - 0.001 * dy_xx - 5 * (y - y**3)

    def output_transform(x, y):
        return (
            x[:, 0:1] ** 2 * paddle.cos(np.pi * x[:, 0:1])
            + x[:, 1:2] * (1 - x[:, 0:1] ** 2) * y
        )

    data = dde.data.TimePDE(
        geomtime, pde, [], num_domain=400, num_boundary=40, num_initial=80
    )
    net = dde.nn.FNN([2] + [20] * 3 + [1], "tanh", "Glorot normal")
    net.apply_output_transform(output_transform)
    return dde.Model(data, net)


def test_allen_cahn_adam_parity_and_lbfgs_handoff():
    results = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(42)
        dde.config.enable_cuda_graph(use_cg)
        model = _build_allen_cahn()
        model.compile("adam", lr=1e-3, verbose=0)
        losshistory, _ = model.train(iterations=20, display_every=10, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner is not None
            assert model._cuda_graph_runner.graph is not None
            assert model._cuda_graph_runner.gradient_handles_valid()
            assert model._cuda_graph_runner.capture_seconds > 0
            assert "CUDA_GRAPH_CAPTURE_SECONDS" not in os.environ
        results[use_cg] = (_flat_params(model), np.asarray(losshistory.loss_train))

        # Handoff to L-BFGS must cleanly reset/release the CUDA Graph and run eager
        dde.optimizers.set_LBFGS_options(maxiter=5)
        model.compile("L-BFGS", verbose=0)
        assert model._cuda_graph_runner is None
        model.train(verbose=0)

    np.testing.assert_allclose(results[False][0], results[True][0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(results[False][1], results[True][1], rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Optimizers, regularizers, and LR decay
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "opt_name,lr,reg,decay",
    [
        ("adam", 1e-2, None, None),
        ("adam", 1e-2, ("l2", 1e-3), None),
        ("adam", 1e-2, ("l1", 1e-3), None),
        ("adam", 1e-2, None, ("inverse time", 0.5)),
        ("adamw", 1e-2, ("l2", 1e-3), None),
        ("sgd", 1e-2, None, None),
        ("rmsprop", 1e-2, None, None),
    ],
)
def test_optimizers_regularizers_and_decay_parity(opt_name, lr, reg, decay):
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(7)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(-1, 1)

        def pde(x, y):
            return -dde.grad.hessian(y, x) - np.pi**2 * paddle.sin(np.pi * x)

        bc = dde.icbc.DirichletBC(geom, lambda x: 0, lambda _, on_b: on_b)
        data = dde.data.PDE(geom, pde, bc, 16, 2)
        net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot uniform", regularization=reg)
        model = dde.Model(data, net)
        model.compile(opt_name, lr=lr, decay=decay, verbose=0)
        model.train(iterations=12, display_every=6, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Resampling (bc_points=False period=1 AND bc_points=True with PointSetBC batch_size)
# --------------------------------------------------------------------------- #
def test_resampler_period_1_stmsffn_and_ndarray_loss_weights():
    """Matches wave_1d.py: STMsFFN + OperatorBC + np.ndarray loss_weights + resampler(period=1)."""
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(11)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)
        td = dde.geometry.TimeDomain(0, 1)
        gt = dde.geometry.GeometryXTime(geom, td)

        def pde(x, y):
            return dde.grad.hessian(y, x, i=1, j=1) - 4.0 * dde.grad.hessian(y, x, i=0, j=0)

        def func(x):
            return np.sin(np.pi * x[:, 0:1]) * np.cos(2 * np.pi * x[:, 1:2])

        bc = dde.icbc.DirichletBC(gt, func, lambda _, on_b: on_b)
        ic1 = dde.icbc.IC(gt, func, lambda _, on_i: on_i)
        ic2 = dde.icbc.OperatorBC(
            gt,
            lambda x, y, _: dde.grad.jacobian(y, x, i=0, j=1),
            lambda x, _: dde.utils.isclose(x[1], 0),
        )
        data = dde.data.TimePDE(
            gt, pde, [bc, ic1, ic2], num_domain=40, num_boundary=20, num_initial=20,
            train_distribution="pseudo",
        )
        net = dde.nn.STMsFFN([2, 16, 16, 1], "tanh", "Glorot uniform", sigmas_x=[1], sigmas_t=[1, 2])
        model = dde.Model(data, net)
        # First train(0) to compute initial losses as np.ndarray (just like wave_1d.py)
        model.compile("adam", lr=1e-3, verbose=0)
        lh0, _ = model.train(0, verbose=0)
        lw = 5.0 / np.maximum(lh0.loss_train[0], 1e-6)
        model.compile("adam", lr=1e-3, loss_weights=lw, verbose=0)
        resampler = dde.callbacks.PDEPointResampler(period=1, pde_points=True, bc_points=False)
        model.train(iterations=10, display_every=5, callbacks=[resampler], verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


def test_resampler_bc_points_true_with_batched_pointsetbc():
    """Matches elliptic_inverse_field_batch.py: PointSetBC(batch_size) + resampler(bc_points=True)."""
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(13)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(-1, 1)

        def pde(x, y):
            return -dde.grad.hessian(y, x, component=0, i=0, j=0) + y[:, 1:2]

        def sol(x):
            return np.sin(np.pi * x)

        bc = dde.icbc.DirichletBC(geom, sol, lambda _, on_b: on_b, component=0)
        ob_x = np.linspace(-1, 1, 200).reshape(200, 1)
        ob_u = np.sin(np.pi * ob_x)
        obs = dde.icbc.PointSetBC(ob_x, ob_u, component=0, batch_size=20)
        resampler = dde.callbacks.PDEPointResampler(period=5, bc_points=True)
        data = dde.data.PDE(geom, pde, [bc, obs], num_domain=40, num_boundary=2)
        net = dde.nn.PFNN([1, [12, 12], [12, 12], 2], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, loss_weights=[1, 10, 100], verbose=0)
        model.train(iterations=12, display_every=12, callbacks=[resampler], verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Inverse problem (external_trainable_variables + auxiliary_var_function)
# --------------------------------------------------------------------------- #
def test_inverse_external_vars_and_auxiliary_vars():
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(17)
        dde.config.enable_cuda_graph(use_cg)
        C1 = dde.Variable(1.0)
        geom = dde.geometry.TimeDomain(0, 1)

        def pde(x, y, aux):
            return dde.grad.jacobian(y, x) - C1 * y - aux

        ic = dde.icbc.IC(geom, lambda x: 1.0, lambda _, on_i: on_i)
        data = dde.data.PDE(
            geom,
            pde,
            [ic],
            num_domain=32,
            num_boundary=2,
            auxiliary_var_function=lambda x: np.sin(x),
        )
        net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-2, external_trainable_variables=[C1], verbose=0)
        model.train(iterations=10, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
            # Verify C1 is tracked in gradient handles
            tracked_ids = {id(p) for p, _, _ in model._cuda_graph_runner._gradient_handles}
            assert id(C1) in tracked_ids
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Operator learning (DeepONet, PDEOperatorCartesianProd, ZCS) & Multi-fidelity
# --------------------------------------------------------------------------- #
def test_deeponet_triple_cartesian_prod_batched():
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(19)
        dde.config.enable_cuda_graph(use_cg)
        rng = np.random.default_rng(0)
        Xb = rng.standard_normal((40, 20)).astype(np.float32)
        Xt = rng.standard_normal((15, 1)).astype(np.float32)
        y = rng.standard_normal((40, 15)).astype(np.float32)
        data = dde.data.TripleCartesianProd((Xb, Xt), y, (Xb, Xt), y)
        net = dde.nn.DeepONetCartesianProd([20, 16, 16], [1, 16, 16], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=10, batch_size=8, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


def test_pde_operator_cartesian_prod_with_2arg_ic():
    """Matches advection_aligned_pideeponet.py: GPU-pure 2-arg IC captures cleanly,
    while a 2-arg BC doing host->device conversion falls back safely to eager."""
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(23)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)
        td = dde.geometry.TimeDomain(0, 1)
        gt = dde.geometry.GeometryXTime(geom, td)

        def pde_fn(x, y, v):
            return dde.grad.jacobian(y, x, j=1) + dde.grad.jacobian(y, x, j=0)

        ic = dde.icbc.IC(gt, lambda x, v: v, lambda _, on_i: on_i)
        pde = dde.data.TimePDE(gt, pde_fn, ic, num_domain=16, num_initial=8, num_test=16)
        fs = dde.data.GRF(length_scale=0.5)
        eval_pts = np.linspace(0, 1, num=10)[:, None]
        data = dde.data.PDEOperatorCartesianProd(
            pde, fs, eval_pts, 16, function_variables=[0], num_test=4, batch_size=4
        )
        net = dde.nn.DeepONetCartesianProd([10, 16, 16], [2, 16, 16], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=8, display_every=8, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)

    # Non-ZCS PDEOperatorCartesianProd with H2D in 2-arg BC -> warns and falls back to eager
    params_h2d = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(24)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)
        td = dde.geometry.TimeDomain(0, 1)
        gt = dde.geometry.GeometryXTime(geom, td)
        bc_h2d = dde.icbc.DirichletBC(
            gt, lambda x, aux: aux * dde.backend.as_tensor(x[:, 0:1]), lambda _, ob: ob
        )
        pde = dde.data.TimePDE(
            gt,
            lambda x, y, v: dde.grad.jacobian(y, x, j=1) - v,
            [bc_h2d],
            num_domain=12,
            num_boundary=6,
            num_test=12,
        )
        fs = dde.data.GRF(length_scale=0.5)
        eval_pts = np.linspace(0, 1, num=10)[:, None]
        data = dde.data.PDEOperatorCartesianProd(
            pde, fs, eval_pts, 8, function_variables=[0], num_test=4, batch_size=4
        )
        net = dde.nn.DeepONetCartesianProd([10, 12, 12], [2, 12, 12], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.train(iterations=5, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner is None
            assert any("CUDA Graph is disabled" in str(item.message) for item in w)
        params_h2d[use_cg] = _flat_params(model)

    np.testing.assert_array_equal(params_h2d[False], params_h2d[True])


def test_mf_func_list_targets_parity():
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(29)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)
        data = dde.data.MfFunc(
            geom,
            lambda x: np.sin(np.pi * x),
            lambda x: 2 * np.sin(np.pi * x) + x,
            num_lo=20,
            num_hi=10,
            num_test=40,
        )
        net = dde.nn.MfNN([1, 16, 1], [16, 1], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=10, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


def test_zcs_model_parity_and_2arg_bc_fallback():
    # 1) 1-arg BC -> CUDA Graph captured and matches eager
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(31)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)
        td = dde.geometry.TimeDomain(0, 1)
        gt = dde.geometry.GeometryXTime(geom, td)

        def pde_fn(x, y, v):
            gy = dde.zcs.LazyGrad(x, y)
            return gy.compute((0, 1)) - 0.01 * gy.compute((2, 0)) - v

        bc = dde.icbc.DirichletBC(gt, lambda _: 0, lambda _, on_b: on_b)
        pde = dde.data.TimePDE(gt, pde_fn, [bc], num_domain=20, num_boundary=8, num_test=16)
        fs = dde.data.GRF(length_scale=0.5)
        eval_pts = np.linspace(0, 1, num=10)[:, None]
        data = dde.zcs.PDEOperatorCartesianProd(
            pde, fs, eval_pts, 12, function_variables=[0], num_test=4, batch_size=4
        )
        net = dde.nn.DeepONetCartesianProd([10, 16, 16], [2, 16, 16], "tanh", "Glorot normal")
        model = dde.zcs.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=8, display_every=8, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner is not None
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)

    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)

    # 2) 2-arg BC in ZCS (like stokes_aligned_zcs_pideeponet) -> warns and falls back to eager
    dde.config.enable_cuda_graph(True)
    geom = dde.geometry.Interval(0, 1)
    td = dde.geometry.TimeDomain(0, 1)
    gt = dde.geometry.GeometryXTime(geom, td)
    bc2 = dde.icbc.DirichletBC(
        gt, lambda x, aux: aux * dde.backend.as_tensor(x[:, 0:1]), lambda _, on_b: on_b
    )
    pde2 = dde.data.TimePDE(gt, lambda x, y, v: dde.zcs.LazyGrad(x, y).compute((0, 1)) - v, [bc2], 16, 8, num_test=16)
    fs = dde.data.GRF(length_scale=0.5)
    eval_pts = np.linspace(0, 1, num=10)[:, None]
    data2 = dde.zcs.PDEOperatorCartesianProd(pde2, fs, eval_pts, 8, function_variables=[0], num_test=4, batch_size=4)
    net2 = dde.nn.DeepONetCartesianProd([10, 12, 12], [2, 12, 12], "tanh", "Glorot normal")
    model2 = dde.zcs.Model(data2, net2)
    model2.compile("adam", lr=1e-3, verbose=0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model2.train(iterations=5, display_every=5, verbose=0)
    assert model2._cuda_graph_runner is None
    assert any("CUDA Graph is disabled" in str(item.message) for item in w)


# --------------------------------------------------------------------------- #
# Lifecycle: shape change, external clear_grad, save/restore, toggle, FPDE/IDE fallback
# --------------------------------------------------------------------------- #
def test_shape_change_add_anchors_and_recapture():
    dde.config.set_random_seed(37)
    dde.config.enable_cuda_graph(True)
    model = _build_allen_cahn()
    model.compile("adam", lr=1e-3, verbose=0)
    model.train(iterations=5, display_every=5, verbose=0)
    g1 = model._cuda_graph_runner.graph
    assert g1 is not None

    # Adding anchors changes train_x shape without re-compiling -> must recapture cleanly
    model.data.add_anchors(np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32))
    model.train(iterations=5, display_every=5, verbose=0)
    g2 = model._cuda_graph_runner.graph
    assert g2 is not None and g2 is not g1
    assert model._cuda_graph_runner.static_inputs.shape[0] == len(model.data.train_x)


def test_invalidation_on_clear_grad_restore_and_runtime_toggle(tmp_path):
    dde.config.set_random_seed(41)
    dde.config.enable_cuda_graph(True)
    model = _build_allen_cahn()
    model.compile("adam", lr=1e-3, verbose=0)
    model.train(iterations=5, display_every=5, verbose=0)
    runner = model._cuda_graph_runner
    g1 = runner.graph
    assert g1 is not None and runner.gradient_handles_valid()

    # Consecutive train() without compile() reuses the same graph
    model.train(iterations=3, display_every=3, verbose=0)
    assert runner.graph is g1

    # External clear_grad(set_to_zero=False) invalidates handles -> next train recaptures
    model.opt.clear_grad(set_to_zero=False)
    assert not runner.gradient_handles_valid()
    model.train(iterations=3, display_every=3, verbose=0)
    assert runner.graph is not None and runner.graph is not g1

    # Save & restore invalidates and recaptures cleanly
    ckpt = model.save(str(tmp_path / "ckpt"))
    model.restore(ckpt)
    assert runner.graph is None
    model.train(iterations=3, display_every=3, verbose=0)
    assert runner.graph is not None

    # Toggling CUDA Graph off mid-session releases the runner and runs eager
    dde.config.disable_cuda_graph()
    model.train(iterations=3, display_every=3, verbose=0)
    assert model._cuda_graph_runner is None


def test_online_function_and_dropout():
    dde.config.set_random_seed(43)
    dde.config.enable_cuda_graph(True)
    geom = dde.geometry.Interval(-1, 1)
    data = dde.data.Function(geom, lambda x: x**2, 32, 16, train_distribution="pseudo", online=True)
    net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot uniform", dropout_rate=0.1)
    model = dde.Model(data, net)
    model.compile("adam", lr=1e-3, verbose=0)
    model.train(iterations=10, display_every=5, verbose=0)
    assert model._cuda_graph_runner.graph is not None


def test_1point_bc_ic_euler_beam_and_periodic_parity():
    """Verify 1-point BCs (Dirichlet, Neumann, Operator, Periodic) capture cleanly and match eager."""
    # 1) Euler beam: 4th-order PDE with 1-point Dirichlet, Neumann, and OperatorBC
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(53)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(0, 1)

        def ddy(x, y):
            return dde.grad.hessian(y, x)

        def dddy(x, y):
            return dde.grad.jacobian(ddy(x, y), x)

        def pde(x, y):
            return dde.grad.hessian(ddy(x, y), x) + 1

        bl = lambda x, ob: ob and dde.utils.isclose(x[0], 0)
        br = lambda x, ob: ob and dde.utils.isclose(x[0], 1)
        bcs = [
            dde.icbc.DirichletBC(geom, lambda x: 0, bl),
            dde.icbc.NeumannBC(geom, lambda x: 0, bl),
            dde.icbc.OperatorBC(geom, lambda x, y, _: ddy(x, y), br),
            dde.icbc.OperatorBC(geom, lambda x, y, _: dddy(x, y), br),
        ]
        data = dde.data.PDE(geom, pde, bcs, num_domain=10, num_boundary=2)
        net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=10, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)
    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)

    # 2) 1D PeriodicBC (1 point per side) + RobinBC
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(59)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(-1, 1)

        def pde(x, y):
            return dde.grad.hessian(y, x) - 2

        bc_p = dde.icbc.PeriodicBC(
            geom, 0, lambda x, ob: ob and dde.utils.isclose(x[0], 1), derivative_order=0
        )
        bc_r = dde.icbc.RobinBC(
            geom, lambda X, y: y, lambda x, ob: ob and dde.utils.isclose(x[0], -1)
        )
        data = dde.data.PDE(geom, pde, [bc_p, bc_r], num_domain=16, num_boundary=2)
        net = dde.nn.FNN([1, 16, 16, 1], "tanh", "Glorot uniform")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=10, display_every=5, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)
    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)


def test_fpde_and_ide_fallback_to_eager():
    dde.config.set_random_seed(47)
    dde.config.enable_cuda_graph(True)

    # IDE fallback
    geom = dde.geometry.TimeDomain(0, 1)
    ic = dde.icbc.IC(geom, lambda x: np.exp(-x), lambda _, on_i: on_i)

    def ide(x, y, int_mat):
        int_mat_t = paddle.to_tensor(int_mat, dde.config.real(paddle), stop_gradient=False)
        rhs = paddle.mm(int_mat_t, y)
        lhs = paddle.grad(y, x, create_graph=True)[0]
        return (lhs + y)[: paddle.numel(rhs)] - rhs

    data_ide = dde.data.IDE(geom, ide, ic, quad_deg=4, num_domain=6, num_boundary=2)
    net_ide = dde.nn.FNN([1, 8, 1], "tanh", "Glorot uniform")
    model_ide = dde.Model(data_ide, net_ide)
    model_ide.compile("adam", lr=1e-3, verbose=0)
    with warnings.catch_warnings(record=True) as w_ide:
        warnings.simplefilter("always")
        model_ide.train(iterations=5, display_every=5, verbose=0)
    assert model_ide._cuda_graph_runner is None
    assert any("IDE" in str(item.message) for item in w_ide)

    # FPDE fallback
    geom_f = dde.geometry.Interval(0, 1)
    bc_f = dde.icbc.DirichletBC(geom_f, lambda x: 0, lambda _, on_b: on_b)

    def fpde(x, y, int_mat):
        int_mat_t = paddle.to_tensor(int_mat, dde.config.real(paddle), stop_gradient=False)
        return paddle.mm(int_mat_t, y)

    data_fpde = dde.data.FPDE(geom_f, fpde, 1.5, bc_f, [11], meshtype="static")
    net_fpde = dde.nn.FNN([1, 8, 1], "tanh", "Glorot uniform")
    model_fpde = dde.Model(data_fpde, net_fpde)
    model_fpde.compile("adam", lr=1e-3, verbose=0)
    with warnings.catch_warnings(record=True) as w_fpde:
        warnings.simplefilter("always")
        model_fpde.train(iterations=5, display_every=5, verbose=0)
    assert model_fpde._cuda_graph_runner is None
    assert any("FPDE" in str(item.message) for item in w_fpde)


# --------------------------------------------------------------------------- #
# Regression tests discovered by the full-example compatibility sweep
# --------------------------------------------------------------------------- #
def test_stack_gt64_matches_paddle_stack_and_avoids_graph_replay_crash():
    """Paddle's variable-length segmented-array stack kernel (num > 64) crashes
    on CUDA Graph replay; bkd.stack falls back to unsqueeze+concat and must be
    numerically identical to paddle.stack."""
    from deepxde import backend as bkd

    n = 80
    rng = np.random.default_rng(0)
    vals_np = [rng.standard_normal((2, 3)).astype(np.float32) for _ in range(n)]
    vals = [paddle.to_tensor(v) for v in vals_np]
    out = bkd.stack(vals, axis=0)
    ref = paddle.stack(vals, axis=0)
    np.testing.assert_array_equal(out.numpy(), ref.numpy())
    # The fallback must also be safe to capture and replay.
    place = cg._get_cuda_place()
    static_vals = [paddle.to_tensor(v, place=place) for v in vals_np]
    for v in static_vals:
        v.stop_gradient = False

    def fn():
        return paddle.mean(bkd.stack(static_vals, axis=0))

    loss = fn()
    loss.backward()
    paddle.device.synchronize(place)
    graph = paddle.device.cuda.graphs.CUDAGraph(place=place, keep_graph=True)
    graph.capture_begin()
    fn()
    graph.capture_end()
    graph.replay()
    paddle.device.synchronize(place)
    graph.reset()


def test_first_step_after_lbfgs_matches_eager_grad_accumulation():
    """Warmup must not clear gradients left by a preceding optimizer (e.g. the
    final L-BFGS closure), otherwise the first Adam step after compile diverges."""
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(20261219)
        dde.config.enable_cuda_graph(use_cg)
        geom = dde.geometry.Interval(-1, 1)
        td = dde.geometry.TimeDomain(0, 0.99)
        gt = dde.geometry.GeometryXTime(geom, td)

        def pde(x, y):
            return (
                dde.grad.jacobian(y, x, i=0, j=1)
                + y * dde.grad.jacobian(y, x, i=0, j=0)
                - 0.01 / np.pi * dde.grad.hessian(y, x, i=0, j=0)
            )

        bc = dde.icbc.DirichletBC(gt, lambda x: 0, lambda _, ob: ob)
        ic = dde.icbc.IC(
            gt, lambda x: -np.sin(np.pi * x[:, 0:1]), lambda _, oi: oi
        )
        data = dde.data.TimePDE(
            gt, pde, [bc, ic], num_domain=200, num_boundary=20, num_initial=20
        )
        net = dde.nn.FNN([2] + [20] * 3 + [1], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=3, display_every=3, verbose=0)
        dde.optimizers.set_LBFGS_options(maxiter=1, maxfun=1, maxcor=10, maxls=1)
        model.compile("L-BFGS", verbose=0)
        model.train(verbose=0)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=3, display_every=3, verbose=0)
        if use_cg:
            assert model._cuda_graph_runner is not None
            assert model._cuda_graph_runner.graph is not None
        params[use_cg] = _flat_params(model)
    np.testing.assert_array_equal(params[False], params[True])


def test_hpo_loop_releases_cuda_graph_memory_without_gc():
    """Repeated Model creation/training (e.g. HPO) must automatically reclaim
    previous CUDA Graph pools without the user calling gc.collect(), and
    finalizing an old runner must never wipe gradients of a live Model sharing
    the same network."""
    import gc
    import weakref

    dde.config.enable_cuda_graph(True)
    geom = dde.geometry.GeometryXTime(
        dde.geometry.Interval(-1, 1), dde.geometry.TimeDomain(0, 1)
    )

    gc.collect()
    paddle.device.cuda.empty_cache()

    # 1) Multi-trial HPO loop (zero manual gc.collect() by user) keeps GPU memory flat.
    reserved = []
    refs = []
    for _ in range(10):
        data = dde.data.TimePDE(
            geom,
            lambda x, y: dde.grad.jacobian(y, x, 0, 1)
            - 0.01 * dde.grad.hessian(y, x, 0, 0),
            [],
            4000,
            200,
            200,
        )
        net = dde.nn.FNN([2, 64, 64, 1], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        model.train(iterations=5, display_every=5, verbose=0)
        assert model._cuda_graph_runner.capture_seconds > 0
        assert "CUDA_GRAPH_CAPTURE_SECONDS" not in os.environ
        refs.append(weakref.ref(model._cuda_graph_runner.graph))
        reserved.append(paddle.device.cuda.memory_reserved())
    assert sum(1 for ref in refs if ref() is not None) == 1
    assert reserved[-1] <= reserved[0] * 1.5

    # 2) Deleting model + gc releases graph & grads even while net stays alive.
    m_ref = weakref.ref(model)
    g_ref = weakref.ref(model._cuda_graph_runner.graph)
    del model
    gc.collect()
    assert m_ref() is None
    assert g_ref() is None
    del net, data

    # 3) Finalizer of an old runner must NOT clear grads of a live Model sharing `net`.
    shared_net = dde.nn.FNN([2, 16, 1], "tanh", "Glorot normal")
    d1 = dde.data.TimePDE(
        geom, lambda x, y: dde.grad.jacobian(y, x, 0, 1) - y, [], 64, 8, 8
    )
    m1 = dde.Model(d1, shared_net)
    m1.compile("adam", lr=1e-3, verbose=0)
    m1.train(iterations=4, display_every=4, verbose=0)
    old_runner = m1._cuda_graph_runner
    del m1

    m2 = dde.Model(d1, shared_net)
    m2.compile("adam", lr=1e-3, verbose=0)
    m2.train(iterations=4, display_every=4, verbose=0)
    live_grad_ptrs = [p.grad.data_ptr() for p in shared_net.parameters() if p.grad is not None]
    assert live_grad_ptrs
    # Simulate delayed finalization of old_runner while m2 is live
    old_runner.invalidate(release_static=True, from_finalizer=True)
    assert [p.grad.data_ptr() for p in shared_net.parameters() if p.grad is not None] == live_grad_ptrs
    assert m2._cuda_graph_runner.gradient_handles_valid()
    del m2, old_runner, shared_net, d1
    gc.collect()
    paddle.device.cuda.empty_cache()


def test_zcs_model_releases_cuda_graph_and_zcs_parameters():
    """zcs.Model must clear graph-owned zcs_parameters on invalidation and keep
    HPO loops bounded."""
    import gc
    import weakref

    dde.config.enable_cuda_graph(True)
    geom = dde.geometry.Interval(0, 1)
    bc = dde.icbc.DirichletBC(geom, lambda x: 0, lambda _, ob: ob)

    def pde(x, u, v):
        grad_u = dde.zcs.LazyGrad(x, u)
        return grad_u.compute((1,)) - v

    pde_data = dde.data.PDE(geom, pde, bc, num_domain=16, num_boundary=2)
    space = dde.data.GRF(1.0)
    eval_pts = np.linspace(0, 1, num=10)[:, None]
    data = dde.zcs.PDEOperatorCartesianProd(pde_data, space, eval_pts, 8, num_test=4)
    net = dde.nn.DeepONetCartesianProd([10, 16, 16], [1, 16, 16], "tanh", "Glorot normal")

    model = dde.zcs.Model(data, net)
    model.compile("adam", lr=1e-3, verbose=0)
    model.train(iterations=5, display_every=5, verbose=0)
    assert model._cuda_graph_runner.graph is not None
    assert model.zcs_parameters is not None

    # Disabling CUDA Graph immediately invalidates active graphs and clears zcs_parameters
    dde.config.disable_cuda_graph()
    assert model._cuda_graph_runner is None
    assert model.zcs_parameters is None

    # Re-enable and verify gc frees graph cleanly
    dde.config.enable_cuda_graph(True)
    model.train(iterations=5, display_every=5, verbose=0)
    g_ref = weakref.ref(model._cuda_graph_runner.graph)
    del model
    gc.collect()
    assert g_ref() is None


def test_review_edge_cases_getitem_loss_weights_robin_and_pointset_replay():
    """Regression tests for edge cases uncovered by PR review & edge-case audit."""
    from deepxde.backend.paddle import cuda_graph as cg

    # 1) _copy_to_static accepts Python float list into float32 tensor without dtype crash
    place = cg._get_cuda_place()
    st = cg._to_static_tensor([1.0, 2.0], stop_gradient=True, place=place)
    cg._copy_to_static(st, [3.0, 4.0])
    np.testing.assert_allclose(st.numpy(), [3.0, 4.0])

    # 2) LossWeightsCache distinguishes shapes & keeps single-entry bound
    lw_cache = cg.LossWeightsCache()
    t1 = lw_cache.get([1.0, 2.0], paddle.float32)
    t2 = lw_cache.get([[1.0], [2.0]], paddle.float32)
    assert list(t1.shape) == [2]
    assert list(t2.shape) == [2, 1]
    t3 = lw_cache.get(np.array(5.0), paddle.float32)
    t4 = lw_cache.get([5.0], paddle.float32)
    assert list(t3.shape) == []
    assert list(t4.shape) == [1]

    # 3) _try_safe_1elem_getitem handles int, step!=1, 3D, None, Ellipsis, and skips CPU tensors
    cpu_t = paddle.to_tensor([[1.0], [2.0]], place=paddle.CPUPlace(), stop_gradient=False)
    assert cg._try_safe_1elem_getitem(cpu_t, slice(0, 1), cache_index=False) is None

    x2d = paddle.randn([6, 3], dtype="float32")
    x2d.stop_gradient = False
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x2d, (0, 1), cache_index=False).numpy(),
        x2d[0, 1].numpy(),
    )
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x2d, (slice(0, 1), 2), cache_index=False).numpy(),
        x2d[0:1, 2].numpy(),
    )
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x2d, (slice(4, 3, -1), slice(1, 2)), cache_index=False).numpy(),
        x2d[4:3:-1, 1:2].numpy(),
    )
    x3d = paddle.randn([4, 3, 2], dtype="float32")
    x3d.stop_gradient = False
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x3d, (0, slice(1, 2), slice(0, 1)), cache_index=False).numpy(),
        x3d[0, 1:2, 0:1].numpy(),
    )
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x3d, (Ellipsis, 0, 1, 0), cache_index=False).numpy(),
        x3d[..., 0, 1, 0].numpy(),
    )
    x1d = paddle.randn([5], dtype="float32")
    x1d.stop_gradient = False
    np.testing.assert_array_equal(
        cg._try_safe_1elem_getitem(x1d, (slice(2, 3), None), cache_index=False).numpy(),
        x1d[2:3, None].numpy(),
    )

    # 4) RobinBC (2-arg func(x, y)) is NOT falsely matched by _get_two_arg_bcs,
    #    while DirichletBC with 2-arg (x, aux) IS matched.
    geom = dde.geometry.Interval(0, 1)
    robin = dde.icbc.RobinBC(geom, lambda x, y: y, lambda _, ob: ob)
    assert cg._get_two_arg_bcs([robin]) == []
    aux_dirichlet = dde.icbc.DirichletBC(geom, lambda x, aux: aux, lambda _, ob: ob)
    assert cg._get_two_arg_bcs([aux_dirichlet]) == [aux_dirichlet]

    # 5) Pure PointSetBC(batch_size) + PDEPointResampler(period=1, bc_points=True)
    #    replays WITHOUT recapturing across minibatches and matches eager.
    params = {}
    for use_cg in [False, True]:
        dde.config.set_random_seed(77)
        dde.config.enable_cuda_graph(use_cg)
        rng = np.random.default_rng(77)
        pts = rng.uniform(-1, 1, (40, 1)).astype(np.float32)
        vals = np.sin(pts).astype(np.float32)
        psbc = dde.icbc.PointSetBC(pts, vals, batch_size=8, shuffle=True)
        data = dde.data.PDE(
            dde.geometry.Interval(-1, 1),
            lambda x, y: dde.grad.hessian(y, x) + y,
            [psbc],
            num_domain=32,
            num_boundary=0,
        )
        net = dde.nn.FNN([1, 16, 1], "tanh", "Glorot normal")
        model = dde.Model(data, net)
        model.compile("adam", lr=1e-3, verbose=0)
        cb = dde.callbacks.PDEPointResampler(period=1, pde_points=False, bc_points=True)
        model.train(iterations=3, display_every=10, callbacks=[cb], verbose=0)
        if use_cg:
            g1 = model._cuda_graph_runner.graph
            assert g1 is not None
        model.train(iterations=5, display_every=10, callbacks=[cb], verbose=0)
        if use_cg:
            # Must replay the exact same graph without recapturing!
            assert model._cuda_graph_runner.graph is g1
        params[use_cg] = _flat_params(model)
    np.testing.assert_allclose(params[False], params[True], rtol=1e-6, atol=1e-6)
