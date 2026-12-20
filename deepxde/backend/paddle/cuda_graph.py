"""CUDA Graph utilities for the PaddlePaddle backend.

Captures the training forward pass, loss computation, and backward pass into a
CUDA Graph while keeping optimizer stepping, learning-rate scheduling, testing,
and callbacks outside the graph.

All Paddle-specific CUDA Graph workarounds (1-element ``SliceGradKernel``
capture guard, batched ``PointSetBC`` static GPU index staging, cached
``loss_weights`` tensors, startup configuration, and multi-model/HPO memory
pool reclamation) are encapsulated in this module so shared cross-backend
files remain minimal.
"""

from contextlib import contextmanager
import gc
import math
import os
import sys
import time
import warnings
import weakref

import numpy as np
import paddle

from .tensor import stack

_INDEX_TENSOR_CACHE = {}
_ACTIVE_GRAPH_RUNNERS = weakref.WeakSet()

_PADDLE_TO_NP_DTYPE = {
    paddle.float16: np.float16,
    paddle.float32: np.float32,
    paddle.float64: np.float64,
    paddle.int32: np.int32,
    paddle.int64: np.int64,
    paddle.uint8: np.uint8,
    paddle.int8: np.int8,
    paddle.int16: np.int16,
    paddle.bool: np.bool_,
}


def _is_gpu_device_str(device):
    return device == "gpu" or device.startswith("gpu:")


def is_cuda_graph_available():
    """Return True if PaddlePaddle supports CUDA Graph on the active CUDA GPU."""
    device = paddle.device.get_device()
    if not _is_gpu_device_str(device):
        return False
    try:
        return bool(
            paddle.device.is_compiled_with_cuda()
            and paddle.device.cuda.device_count() > 0
            and paddle.device.cuda.graphs.is_cuda_graph_supported()
        )
    except Exception:
        return False


def _supports_color(stream):
    if os.getenv("NO_COLOR"):
        return False
    if os.getenv("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


def init_cuda_graph(rank=0):
    """Initialize CUDA Graph config flag from ``DDE_CUDA_GRAPH`` on Paddle import."""
    env_val = os.getenv("DDE_CUDA_GRAPH")
    if env_val is not None and env_val.strip().lower() in ["1", "true", "yes", "on"]:
        if is_cuda_graph_available():
            if rank == 0:
                print(
                    "Enable CUDA Graph for backend PaddlePaddle.\n",
                    file=sys.stderr,
                    flush=True,
                )
            return True
        warnings.warn(
            "DDE_CUDA_GRAPH is set, but CUDA Graph is not available on the current "
            "device; falling back to eager execution.",
            stacklevel=2,
        )
        return False
    if env_val is None and rank == 0 and is_cuda_graph_available():
        msg = (
            "CUDA Graph is available for backend PaddlePaddle and is recommended for "
            "faster training with the latest PaddlePaddle. Enable it with "
            "DDE_CUDA_GRAPH=1 or dde.config.enable_cuda_graph()."
        )
        if _supports_color(sys.stderr):
            msg = f"\033[1;33m{msg}\033[0m"
        print(f"\n{msg}\n", file=sys.stderr, flush=True)
    return False


def _get_cuda_place():
    """Return the active ``paddle.CUDAPlace``, or ``None`` if not on a CUDA GPU."""
    device = paddle.device.get_device()
    if not _is_gpu_device_str(device):
        return None
    if ":" in device:
        device_id = int(device.split(":", 1)[1])
    else:
        device_id = 0
    return paddle.CUDAPlace(device_id)


def _paddle_index_tensor(idx, place, cache=True):
    """Return a 1-element int64 GPU tensor ``[idx]`` on ``place``.

    Uses ``paddle.full`` (a pure GPU fill kernel with no host-to-device memcpy)
    under ``device_guard(place)`` so it is safe on any GPU. When ``cache=False``
    (inside ``capture_begin()``), the newly allocated tensor is never stored in
    the global cache so graph-pool memory cannot leak or be poisoned by an
    unreplayed capture.
    """
    dev_str = f"gpu:{place.gpu_device_id()}"
    key = (idx, dev_str)
    tensor = _INDEX_TENSOR_CACHE.get(key)
    if tensor is not None:
        return tensor
    with paddle.device.device_guard(dev_str):
        tensor = paddle.full([1], idx, dtype="int64")
    if cache:
        _INDEX_TENSOR_CACHE[key] = tensor
    return tensor


def _to_static_tensor(value, stop_gradient=True, place=None):
    """Allocate static GPU tensor storage mirroring ``value``.

    Supports ``None``, ``paddle.Tensor``, ``np.ndarray``, tuples of arrays or
    tensors (e.g., DeepONet/MIONet), and lists of arrays (e.g., MfFunc/MfDataSet,
    stacked into a single tensor by ``paddle.to_tensor``).
    """
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(
            _to_static_tensor(v, stop_gradient=stop_gradient, place=place)
            for v in value
        )
    if paddle.is_tensor(value):
        if place is not None and value.place != place:
            tensor = value.to(device=place).detach().clone()
        else:
            tensor = value.detach().clone()
        tensor.stop_gradient = stop_gradient
        return tensor
    return paddle.to_tensor(value, place=place, stop_gradient=stop_gradient)


def _copy_to_static(static, new_value):
    """Copy ``new_value`` into ``static`` GPU tensor storage in place.

    Preserves tensor object identities and GPU memory addresses required by
    CUDA Graph replay.
    """
    if static is None:
        return
    if isinstance(static, tuple):
        for s_item, n_item in zip(static, new_value):
            _copy_to_static(s_item, n_item)
        return
    if paddle.is_tensor(new_value):
        src = (
            new_value
            if (new_value.place == static.place or new_value.place.is_cpu_place())
            else new_value.to(device=static.place)
        )
        # Blocking copy when staging from non-pinned CPU memory prevents races.
        static.detach().copy_(src, blocking=src.place.is_cpu_place())
        return
    np_dtype = _PADDLE_TO_NP_DTYPE.get(static.dtype)
    if isinstance(new_value, np.ndarray):
        arr = (
            new_value.astype(np_dtype, copy=False)
            if np_dtype is not None and new_value.dtype != np_dtype
            else new_value
        )
    else:
        arr = np.asarray(new_value, dtype=np_dtype)
    static.detach().set_value(np.ascontiguousarray(arr))


def _value_spec(value):
    """Return a lightweight structural/shape/dtype signature for ``value``."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return ("tuple", tuple(_value_spec(v) for v in value))
    if paddle.is_tensor(value):
        return ("tensor", tuple(value.shape), str(value.dtype))
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, str(value.dtype))
    if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
        return ("list", len(value), tuple((a.shape, str(a.dtype)) for a in value))
    arr = np.asarray(value)
    return ("array_like", arr.shape, str(arr.dtype))


def _clear_tensor_grads(value):
    """Release gradient buffers on static input or trainable tensors."""
    if value is None:
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _clear_tensor_grads(item)
    elif paddle.is_tensor(value):
        # Use clear_gradient(False) (positional-only) to release the underlying
        # grad storage instead of zeroing it in place, which is required to free
        # CUDA Graph private memory pools.
        value.clear_gradient(False)


def _train_x_id(data):
    """Return the object id of ``data.train_x`` (or ``None`` if absent)."""
    if data is None:
        return None
    train_x = getattr(data, "train_x", None)
    return None if train_x is None else id(train_x)


def _get_model_bcs(model):
    """Return the sequence of BC objects attached to ``model.data`` (if any)."""
    data = model.data
    bcs = getattr(data, "bcs", None)
    if bcs is None:
        inner_pde = getattr(data, "pde", None)
        bcs = getattr(inner_pde, "bcs", None)
    return bcs or ()


def _autocache_bc_types(include_robin=False):
    """Return BC/IC classes whose ``func`` uses ``npfunc_range_autocache``."""
    # pylint: disable=import-outside-toplevel
    from ...icbc import DirichletBC, IC, Interface2DBC, NeumannBC, RobinBC

    types = (DirichletBC, NeumannBC, IC, Interface2DBC)
    return types + (RobinBC,) if include_robin else types


def _has_cached_bc_funcs(model):
    """Return True if any BC on ``model`` caches NumPy values via ``npfunc_range_autocache``."""
    bcs = _get_model_bcs(model)
    if not bcs:
        return False
    cached_types = _autocache_bc_types(include_robin=True)
    return any(isinstance(bc, cached_types) for bc in bcs)


def _get_two_arg_bcs(bcs):
    """Return autocache BCs/ICs whose ``func`` defines a 2-arg (uncached aux) callback."""
    if not bcs:
        return []
    from ... import utils  # pylint: disable=import-outside-toplevel

    cached_types = _autocache_bc_types()
    result = []
    for bc in bcs:
        if not isinstance(bc, cached_types):
            continue
        func = getattr(bc, "func", None)
        if func is not None:
            try:
                if utils.get_num_args(func) == 2:
                    result.append(bc)
            except (TypeError, ValueError):
                pass
    return result


def _bc_batch_index_specs(bcs):
    """Return ``((shape, dtype), ...)`` for batched BC ``batch_indices``."""
    specs = []
    for bc in bcs:
        raw_idx = getattr(bc, "batch_indices", None)
        if raw_idx is None:
            specs.append(None)
        elif paddle.is_tensor(raw_idx):
            specs.append((tuple(raw_idx.shape), str(raw_idx.dtype)))
        else:
            arr = np.asarray(raw_idx)
            specs.append((arr.shape, str(arr.dtype)))
    return tuple(specs)


def _loss_weights_signature(loss_weights):
    """Return a hashable signature for ``model.loss_weights``."""
    if loss_weights is None:
        return None
    if paddle.is_tensor(loss_weights):
        return (
            "tensor",
            id(loss_weights),
            loss_weights.data_ptr(),
            tuple(loss_weights.shape),
            str(loss_weights.dtype),
            str(loss_weights.place),
        )
    if isinstance(loss_weights, (list, tuple)) and any(
        paddle.is_tensor(w) for w in loss_weights
    ):
        return (
            "tensor_seq",
            tuple(
                (id(w), w.data_ptr(), tuple(w.shape), str(w.dtype))
                if paddle.is_tensor(w)
                else float(w)
                for w in loss_weights
            ),
        )
    arr = np.asarray(loss_weights)
    return ("array", arr.shape, tuple(float(w) for w in arr.ravel()))


def _data_bc_state(model):
    """Return ``(signature, retained_refs)`` describing BC/loss-weight state.

    Retaining references to ``train_x_bc`` and ``train_bc`` on the runner
    prevents CPython from recycling freed ``PyObject*`` addresses (ABA reuse)
    across ``resample_train_points(bc_points=True)``.

    When all BCs are ``PointSetBC``/``PointSetOperatorBC`` (no cached NumPy BC
    functions), ``train_x_bc`` identity is omitted so batched point-set
    resampling replays via in-place static GPU index updates without recapturing.
    """
    data = model.data
    bcs = _get_model_bcs(model)
    num_bcs = getattr(data, "num_bcs", None)
    num_bcs_sig = None if num_bcs is None else tuple(num_bcs)
    bc_idx_specs = _bc_batch_index_specs(bcs)

    retained = []
    if _has_cached_bc_funcs(model):
        train_x_bc = getattr(data, "train_x_bc", None)
        train_bc = getattr(data, "train_bc", None)
        train_x_bc_id = None if train_x_bc is None else id(train_x_bc)
        train_bc_id = None if train_bc is None else id(train_bc)
        if train_x_bc is not None:
            retained.append(train_x_bc)
        if train_bc is not None:
            retained.append(train_bc)
    else:
        train_x_bc_id = None
        train_bc_id = None

    lw_sig = _loss_weights_signature(model.loss_weights)
    sig = (train_x_bc_id, num_bcs_sig, bc_idx_specs, train_bc_id, lw_sig)
    return sig, tuple(retained)


class LossWeightsCache:
    """Single-entry GPU cache for ``model.loss_weights``.

    Avoids per-step host-to-device ``paddle.to_tensor(loss_weights)`` calls
    inside CUDA Graph capture while preventing unbounded cache growth when
    weights are adapted dynamically across epochs.
    """

    def __init__(self):
        self._key = None
        self._tensor = None

    def get(self, loss_weights, dtype):
        dev = paddle.device.get_device()
        if paddle.is_tensor(loss_weights):
            tensor = loss_weights
            if str(tensor.place).lower() != f"place({dev})":
                tensor = tensor.to(device=dev)
            return tensor if tensor.dtype == dtype else tensor.astype(dtype)
        if isinstance(loss_weights, (list, tuple)) and any(
            paddle.is_tensor(w) for w in loss_weights
        ):
            items = [
                (w if w.dtype == dtype else w.astype(dtype))
                if paddle.is_tensor(w)
                else paddle.full([], float(w), dtype=dtype)
                for w in loss_weights
            ]
            return stack(items, axis=0)

        arr = np.asarray(loss_weights)
        key = (arr.shape, tuple(float(w) for w in arr.ravel()), str(dtype), dev)
        if key != self._key or self._tensor is None:
            self._tensor = paddle.to_tensor(arr, dtype=dtype)
            self._key = key
        return self._tensor


def is_model_compatible(model, trainable_variables):
    """Check whether ``model`` can safely run with Paddle CUDA Graph.

    Returns:
        tuple[bool, str]: ``(compatible, reason)``.
    """
    if not is_cuda_graph_available():
        return False, "CUDA Graph is not available on the current device."

    if isinstance(model.opt, paddle.optimizer.LBFGS):
        return False, "L-BFGS optimizer is not supported by CUDA Graph."

    if not trainable_variables or not any(
        not p.stop_gradient for p in trainable_variables
    ):
        return False, "model has no trainable variables."

    # Import lazily to avoid circular imports during package initialization.
    from ...data import FPDE, IDE, PDEOperator  # pylint: disable=import-outside-toplevel

    data = model.data
    if isinstance(data, (FPDE, IDE)):
        return (
            False,
            f"data class '{type(data).__name__}' constructs tensors from NumPy/sparse "
            "integration matrices inside the PDE callback, which is incompatible with "
            "CUDA Graph capture.",
        )

    if isinstance(data, PDEOperator):
        inner_bcs = getattr(getattr(data, "pde", None), "bcs", None)
        if _get_two_arg_bcs(inner_bcs):
            return (
                False,
                "PDEOperator with 2-argument auxiliary BC functions passes NumPy "
                "arrays into forward, which is incompatible with CUDA Graph.",
            )

    return True, ""


def _normalize_getitem_items(item, ndim):
    """Expand Ellipsis and pad trailing slices, or return None if unsupported."""
    items = item if isinstance(item, tuple) else (item,)
    explicit_dims = 0
    ellipsis_pos = None
    for idx_pos, it in enumerate(items):
        if it is Ellipsis:
            if ellipsis_pos is not None:
                return None
            ellipsis_pos = idx_pos
        elif it is None:
            continue
        elif isinstance(it, (slice, int, np.integer)) and not isinstance(it, bool):
            explicit_dims += 1
        else:
            return None

    if explicit_dims > ndim:
        return None
    pad = (slice(None),) * (ndim - explicit_dims)
    if ellipsis_pos is not None:
        return items[:ellipsis_pos] + pad + items[ellipsis_pos + 1 :]
    return items + pad


def _plan_1elem_gather(shape, items):
    """Compute ``(gather_ops, unsqueeze_axes)`` for a 1-element slice, or ``None``."""
    axis = 0
    out_axis = 0
    gather_ops = []  # (axis, index_int, squeeze_bool)
    unsqueeze_axes = []
    for it in items:
        if it is None:
            unsqueeze_axes.append(out_axis)
            out_axis += 1
            continue
        dim = shape[axis]
        if isinstance(it, (int, np.integer)):
            idx_val = int(it)
            if idx_val < 0:
                idx_val += dim
            if not 0 <= idx_val < dim:
                return None
            gather_ops.append((axis, idx_val, True))
        else:
            start, stop, step = it.indices(dim)
            if len(range(start, stop, step)) != 1:
                return None
            if dim > 1:
                gather_ops.append((axis, start, False))
            out_axis += 1
        axis += 1
    return (gather_ops, unsqueeze_axes) if gather_ops else None


def _try_safe_1elem_getitem(tensor, item, cache_index):
    """Replace 1-element differentiable GPU slicing/indexing with ``paddle.gather``.

    Paddle's ``SliceGradKernel`` invalidates CUDA Graph capture whenever
    ``out_grad.numel() == 1`` and ``in.numel() > 1``. Returns ``None`` to fall
    through to standard ``Tensor.__getitem__`` for all other indexing patterns.
    """
    if tensor.stop_gradient or tensor.ndim < 1 or not tensor.place.is_gpu_place():
        return None
    shape = tuple(tensor.shape)
    if math.prod(shape) <= 1:
        return None

    items = _normalize_getitem_items(item, tensor.ndim)
    plan = None if items is None else _plan_1elem_gather(shape, items)
    if plan is None:
        return None

    gather_ops, unsqueeze_axes = plan
    out = tensor
    squeeze_axes = []
    for ax, idx_val, do_squeeze in gather_ops:
        out = paddle.gather(
            out,
            _paddle_index_tensor(idx_val, tensor.place, cache=cache_index),
            axis=ax,
        )
        if do_squeeze:
            squeeze_axes.append(ax)
    if squeeze_axes:
        out = paddle.squeeze(out, axis=squeeze_axes)
    for uax in unsqueeze_axes:
        out = paddle.unsqueeze(out, axis=uax)
    return out


@contextmanager
def _capture_guards(model, static_bc_indices, capturing=False, h2d_flag=None):
    """Scoped runtime guards active ONLY during warmup and CUDA Graph capture.

    1. Replaces 1-element differentiable GPU slices/indices on
       ``paddle.Tensor.__getitem__`` with ``paddle.gather`` using GPU index
       tensors (avoiding Paddle's ``SliceGradKernel`` capture invalidation).
    2. Temporarily binds pre-staged GPU index tensors onto batched
       ``PointSetBC`` / ``PointSetOperatorBC`` instances so
       ``self.values[self.batch_indices]`` avoids host-to-device copies inside
       capture, restoring the original NumPy arrays on exit.
    3. During warmup (when ``h2d_flag`` is provided), watches 2-argument
       uncached auxiliary BC callbacks for host-to-device tensor creation so
       incompatible callbacks fall back cleanly to eager before capture begins.
    """
    orig_getitem = paddle.Tensor.__getitem__
    cache_index = not capturing

    def _safe_getitem(tensor, item):
        res = _try_safe_1elem_getitem(tensor, item, cache_index=cache_index)
        if res is not None:
            return res
        return orig_getitem(tensor, item)

    saved_bc_indices = []
    bcs = _get_model_bcs(model)
    for bc in bcs:
        idx_tensor = static_bc_indices.get(id(bc))
        if idx_tensor is not None:
            saved_bc_indices.append((bc, bc.batch_indices))
            bc.batch_indices = idx_tensor

    saved_two_arg_funcs = []
    if h2d_flag is not None:
        for bc in _get_two_arg_bcs(bcs):
            orig_bc_func = bc.func

            def _make_watched(fn):
                def _watched(*args, **kwargs):
                    orig_to = paddle.to_tensor
                    orig_as = paddle.as_tensor
                    tensor_obj = getattr(paddle, "tensor", None)
                    has_method = hasattr(tensor_obj, "method")
                    orig_method = tensor_obj.method if has_method else None

                    def _wrap_creator(creator):
                        def _checked(data, *a, **kw):
                            if not paddle.is_tensor(data):
                                h2d_flag[0] = True
                            return creator(data, *a, **kw)

                        return _checked

                    paddle.to_tensor = _wrap_creator(orig_to)
                    paddle.as_tensor = _wrap_creator(orig_as)
                    if has_method:
                        tensor_obj.method = _wrap_creator(orig_method)
                    try:
                        return fn(*args, **kwargs)
                    finally:
                        paddle.to_tensor = orig_to
                        paddle.as_tensor = orig_as
                        if has_method:
                            tensor_obj.method = orig_method

                return _watched

            saved_two_arg_funcs.append((bc, orig_bc_func))
            bc.func = _make_watched(orig_bc_func)

    paddle.Tensor.__getitem__ = _safe_getitem
    try:
        yield
    finally:
        paddle.Tensor.__getitem__ = orig_getitem
        for bc, orig_bc_func in saved_two_arg_funcs:
            bc.func = orig_bc_func
        for bc, orig_idx in saved_bc_indices:
            bc.batch_indices = orig_idx


def _set_net_auxiliary_vars(net, value):
    """Assign ``auxiliary_vars`` without polluting plain ``paddle.nn.Layer._buffers``."""
    from ...nn.paddle.nn import NN  # pylint: disable=import-outside-toplevel

    if isinstance(net, NN):
        net.auxiliary_vars = value
    else:
        object.__setattr__(net, "auxiliary_vars", value)


class CudaGraphStepRunner:
    """Manage warmup, capture, replay, and invalidation of a Paddle CUDA Graph.

    The captured graph contains the model forward pass, PDE/BC/data loss
    computation, loss summation, and backward propagation. Optimizer stepping,
    learning-rate scheduling, testing, and callbacks remain outside the graph.
    """

    def __init__(
        self,
        model,
        trainable_variables,
        forward_fn,
        forward_backward_fn,
        input_stop_gradient=False,
    ):
        self._model_ref = weakref.ref(model)
        self.trainable_variables = list(trainable_variables)
        self.forward_fn = forward_fn
        self.forward_backward_fn = forward_backward_fn
        self.input_stop_gradient = input_stop_gradient

        self.place = None
        self.static_inputs = None
        self.static_targets = None
        self.static_aux_vars = None
        self._static_bc_indices = {}
        self._last_bc_indices_raw = {}
        self._io_spec = None
        self._bc_signature = None
        self._bc_retained_refs = ()

        self._warmed_up = False
        self._warmed_train_x_id = None
        self.graph = None
        self.capture_seconds = None
        self.incompatible_reason = None
        self._output_loss = None
        self._gradient_handles = ()
        self._param_ptrs = ()

    @property
    def model(self):
        """Return the owning ``Model`` instance, or ``None`` if collected."""
        return self._model_ref()

    def __del__(self, _is_finalizing=sys.is_finalizing):
        if _is_finalizing():
            return
        try:
            self.invalidate(release_static=True, from_finalizer=True)
        except Exception:
            pass

    def gradient_handles_valid(self):
        """Return True if parameters and their gradient buffers match capture time."""
        if not self._gradient_handles:
            return False
        for param, param_ptr in self._param_ptrs:
            if param.data_ptr() != param_ptr:
                return False
        for param, grad_ref, grad_ptr in self._gradient_handles:
            current = param.grad
            if current is None or current.data_ptr() != grad_ptr:
                return False
            if current is not grad_ref:
                is_shared = getattr(
                    current, "_is_shared_underline_tensor_with", None
                )
                if is_shared is not None and not is_shared(grad_ref):
                    return False
        return True

    def invalidate(self, release_static=False, from_finalizer=False):
        """Discard the captured graph and release its GPU memory pool."""
        grad_handles = self._gradient_handles
        self._output_loss = None
        self._gradient_handles = ()
        self._param_ptrs = ()
        graph = self.graph
        self.graph = None
        _ACTIVE_GRAPH_RUNNERS.discard(self)

        if graph is not None:
            model = self._model_ref()
            try:
                # Release graph-owned gradient storage before resetting the graph pool.
                if from_finalizer:
                    # Only clear grads whose pointer still belongs to this graph so
                    # an asynchronously finalized runner cannot wipe a live model
                    # sharing the same network parameters.
                    for param, _, grad_ptr in grad_handles:
                        cur = param.grad
                        if cur is not None and cur.data_ptr() == grad_ptr:
                            param.clear_gradient(False)
                else:
                    if model is not None and model.opt is not None:
                        model.opt.clear_grad(set_to_zero=False)
                    _clear_tensor_grads(self.trainable_variables)
                _clear_tensor_grads(self.static_inputs)
                if model is not None:
                    zcs_params = getattr(model, "zcs_parameters", None)
                    if zcs_params is not None:
                        _clear_tensor_grads(zcs_params.get("leaves"))
                        model.zcs_parameters = None
            finally:
                try:
                    graph.reset()
                except Exception:
                    pass

        self._warmed_up = False
        self._warmed_train_x_id = None
        if release_static:
            self.static_inputs = None
            self.static_targets = None
            self.static_aux_vars = None
            self._static_bc_indices.clear()
            self._last_bc_indices_raw.clear()
            self._io_spec = None
            self._bc_signature = None
            self._bc_retained_refs = ()
            self.place = None

    def _sync_bc_batch_indices(self, model, place, allow_realloc=True):
        """Stage batched BC ``batch_indices`` into static GPU tensors outside capture."""
        for bc in _get_model_bcs(model):
            raw_idx = getattr(bc, "batch_indices", None)
            if raw_idx is None:
                continue
            bc_key = id(bc)
            static_idx = self._static_bc_indices.get(bc_key)
            if (
                static_idx is not None
                and self._last_bc_indices_raw.get(bc_key) is raw_idx
                and static_idx.place == place
            ):
                continue

            if paddle.is_tensor(raw_idx):
                raw_shape = tuple(raw_idx.shape)
                raw_dtype = raw_idx.dtype
            else:
                arr = np.asarray(raw_idx)
                raw_shape = arr.shape
                raw_dtype = str(arr.dtype)

            need_alloc = (
                static_idx is None
                or tuple(static_idx.shape) != raw_shape
                or static_idx.place != place
                or (
                    paddle.is_tensor(raw_idx)
                    and static_idx.dtype != raw_dtype
                )
                or (
                    not paddle.is_tensor(raw_idx)
                    and _PADDLE_TO_NP_DTYPE.get(static_idx.dtype) != np.dtype(raw_dtype)
                )
            )
            if need_alloc:
                if not allow_realloc:
                    raise RuntimeError(
                        "Cannot reallocate static BC index buffer during graph replay."
                    )
                self._static_bc_indices[bc_key] = _to_static_tensor(
                    raw_idx, stop_gradient=True, place=place
                )
            else:
                _copy_to_static(static_idx, raw_idx)
            self._last_bc_indices_raw[bc_key] = raw_idx

    def _allocate_or_copy_static(self, model, batch, io_spec, place):
        """Allocate static GPU storage on first use, or copy new batch data in place."""
        inputs, targets, auxiliary_vars = batch
        if self.static_inputs is None:
            self.place = place
            self.static_inputs = _to_static_tensor(
                inputs, stop_gradient=self.input_stop_gradient, place=place
            )
            self.static_targets = _to_static_tensor(
                targets, stop_gradient=True, place=place
            )
            self.static_aux_vars = _to_static_tensor(
                auxiliary_vars, stop_gradient=True, place=place
            )
            self._io_spec = io_spec
        else:
            _copy_to_static(self.static_inputs, inputs)
            _copy_to_static(self.static_targets, targets)
            _copy_to_static(self.static_aux_vars, auxiliary_vars)
        self._sync_bc_batch_indices(model, place, allow_realloc=True)

    def _check_invalidation(self, place, io_spec, bc_sig):
        """Invalidate if device, batch shape/dtype, BC structure, or grad handles changed."""
        if (self.place is not None and place != self.place) or (
            self._io_spec is not None and io_spec != self._io_spec
        ):
            self.invalidate(release_static=True)
        elif (self._bc_signature is not None and bc_sig != self._bc_signature) or (
            self.graph is not None and not self.gradient_handles_valid()
        ):
            self.invalidate(release_static=False)

    def _warmup_resampled_bc_cache(self, model):
        """Populate ``npfunc_range_autocache`` if ``train_x`` changed since warmup."""
        cur_train_x_id = _train_x_id(model.data)
        if _has_cached_bc_funcs(model) and cur_train_x_id != self._warmed_train_x_id:
            with _capture_guards(model, self._static_bc_indices, capturing=False):
                self.forward_fn(
                    self.static_inputs,
                    self.static_targets,
                    self.static_aux_vars,
                )
            self._warmed_train_x_id = cur_train_x_id

    def _abort_capture(self, graph, capturing):
        """Clean up CUDA Graph and autograd state after a failed capture."""
        if capturing:
            try:
                graph.capture_end()
            except Exception:
                pass
        from ... import gradients as grad  # pylint: disable=import-outside-toplevel

        grad.clear()
        self.invalidate(release_static=False)
        if getattr(graph, "_graph", None) is not None:
            try:
                graph.reset()
            except Exception:
                pass

    def _record_capture_handles(self, elapsed):
        """Snapshot parameter and gradient buffer addresses after capture."""
        self._gradient_handles = tuple(
            (param, param.grad, param.grad.data_ptr())
            for param in self.trainable_variables
            if param.grad is not None
        )
        self._param_ptrs = tuple(
            (param, param.data_ptr()) for param in self.trainable_variables
        )
        self.capture_seconds = elapsed

    def _run_warmup(self, model, batch, step_state):
        """Run eager warmup to allocate buffers, populate caches, and detect H2D BCs."""
        place, io_spec, bc_sig, bc_refs = step_state
        self._allocate_or_copy_static(model, batch, io_spec, place)
        self._bc_signature = bc_sig
        self._bc_retained_refs = bc_refs
        # Do not clear parameter gradients here: eager training accumulates
        # onto any gradients left by a previous optimizer (e.g. L-BFGS),
        # preserving numerical parity for the first step after `compile`.
        _clear_tensor_grads(self.static_inputs)
        h2d_detected = [False]
        with _capture_guards(
            model, self._static_bc_indices, capturing=False, h2d_flag=h2d_detected
        ):
            loss = self.forward_backward_fn(
                self.static_inputs,
                self.static_targets,
                self.static_aux_vars,
                retain_graph=False,
            )
        if h2d_detected[0]:
            self.incompatible_reason = (
                f"{type(model.data).__name__} has a 2-argument auxiliary BC "
                "function that converts host/NumPy data to tensors inside "
                "forward, which is incompatible with CUDA Graph."
            )
            return loss, True
        self._warmed_train_x_id = _train_x_id(model.data)
        self._warmed_up = True
        return loss, True

    def _capture_and_replay(self, model, batch, step_state):
        """Capture the forward-backward CUDA Graph and immediately replay it."""
        place, io_spec, bc_sig, bc_refs = step_state
        # Reclaim any unreachable previous Models/CUDA Graphs before
        # allocating a new private graph pool (prevents OOM in HPO loops).
        if _ACTIVE_GRAPH_RUNNERS:
            gc.collect()

        self._allocate_or_copy_static(model, batch, io_spec, place)
        self._bc_signature = bc_sig
        self._bc_retained_refs = bc_refs
        self._warmup_resampled_bc_cache(model)

        # Release gradients so the captured backward uses overwrite semantics.
        model.opt.clear_grad(set_to_zero=False)
        _clear_tensor_grads(self.trainable_variables)
        _clear_tensor_grads(self.static_inputs)
        paddle.device.synchronize(self.place)

        graph = paddle.device.cuda.graphs.CUDAGraph(place=self.place, keep_graph=True)
        started = time.perf_counter()
        capturing = False
        try:
            with _capture_guards(model, self._static_bc_indices, capturing=True):
                graph.capture_begin()
                capturing = True
                # retain_graph=True keeps graph-pool-owned backward buffers
                # valid across replays when higher-order AD is captured.
                output_loss = self.forward_backward_fn(
                    self.static_inputs,
                    self.static_targets,
                    self.static_aux_vars,
                    retain_graph=True,
                )
                graph.capture_end()
                capturing = False
            self.graph = graph
            self._output_loss = output_loss
            _ACTIVE_GRAPH_RUNNERS.add(self)
            self.graph.replay()
        except BaseException:
            self._abort_capture(graph, capturing)
            raise

        self._record_capture_handles(time.perf_counter() - started)
        return self._output_loss, False

    def _run_replay(self, model, batch):
        """Copy new batch values into static buffers and replay the captured graph."""
        inputs, targets, auxiliary_vars = batch
        _copy_to_static(self.static_inputs, inputs)
        _copy_to_static(self.static_targets, targets)
        _copy_to_static(self.static_aux_vars, auxiliary_vars)
        self._sync_bc_batch_indices(model, self.place, allow_realloc=False)
        if not model.net.training:
            model.net.train()
        _set_net_auxiliary_vars(model.net, self.static_aux_vars)
        self.graph.replay()
        return self._output_loss, False

    def run(self, inputs, targets, auxiliary_vars):
        """Execute one forward-backward step via warmup, capture, or replay.

        Returns:
            tuple[paddle.Tensor, bool]: ``(total_loss, need_clear_grad)``.
        """
        model = self._model_ref()
        if model is None:
            self.invalidate(release_static=True)
            raise RuntimeError("Owning Model has been garbage-collected.")

        place = _get_cuda_place()
        if place is None:
            self.invalidate(release_static=True)
            raise RuntimeError("CUDA Graph requires an active CUDA GPU device.")

        batch = (inputs, targets, auxiliary_vars)
        io_spec = tuple(_value_spec(v) for v in batch)
        bc_sig, bc_refs = _data_bc_state(model)
        self._check_invalidation(place, io_spec, bc_sig)

        step_state = (place, io_spec, bc_sig, bc_refs)
        if not self._warmed_up:
            return self._run_warmup(model, batch, step_state)
        if self.graph is None:
            return self._capture_and_replay(model, batch, step_state)
        return self._run_replay(model, batch)


def _set_model_runner(model, runner):
    model._cuda_graph_runner = runner  # pylint: disable=protected-access


def _set_model_incompatible(model, flag):
    model._cuda_graph_incompatible = flag  # pylint: disable=protected-access


def warn_incompatible(reason):
    """Emit a warning when CUDA Graph falls back to eager execution."""
    warnings.warn(
        f"CUDA Graph is disabled for this model and falling back to eager execution: {reason}",
        UserWarning,
        stacklevel=4,
    )


def invalidate_model_graph(model, release_static=False):
    """Invalidate the CUDA Graph runner attached to ``model`` (if any)."""
    runner = getattr(model, "_cuda_graph_runner", None)
    if runner is not None:
        runner.invalidate(release_static=release_static)
        if release_static:
            _set_model_runner(model, None)


def invalidate_all_graphs(release_static=True):
    """Invalidate all live CUDA Graph runners (e.g. when ``disable_cuda_graph`` is called)."""
    for runner in list(_ACTIVE_GRAPH_RUNNERS):
        model = runner.model
        if model is not None:
            invalidate_model_graph(model, release_static=release_static)
        else:
            runner.invalidate(release_static=release_static)


def reset_model_state(model):
    """Reset CUDA Graph state on ``model`` during ``compile``."""
    invalidate_model_graph(model, release_static=True)
    _set_model_runner(model, None)
    _set_model_incompatible(model, False)


def _get_or_create_runner(
    model,
    trainable_variables,
    outputs_losses_train,
    input_stop_gradient=False,
):
    runner = getattr(model, "_cuda_graph_runner", None)
    if runner is not None:
        return runner
    if getattr(model, "_cuda_graph_incompatible", False):
        return None
    compatible, reason = is_model_compatible(model, trainable_variables)
    if not compatible:
        warn_incompatible(reason)
        _set_model_incompatible(model, True)
        return None

    def forward_backward(inputs, targets, auxiliary_vars, retain_graph=False):
        losses = outputs_losses_train(inputs, targets, auxiliary_vars)[1]
        total_loss = paddle.sum(losses)
        total_loss.backward(retain_graph=retain_graph)
        return total_loss

    runner = CudaGraphStepRunner(
        model,
        trainable_variables,
        outputs_losses_train,
        forward_backward,
        input_stop_gradient=input_stop_gradient,
    )
    _set_model_runner(model, runner)
    return runner


def wrap_train_step(
    model,
    outputs_losses_train,
    eager_train_step,
    trainable_variables=None,
    input_stop_gradient=False,
):
    """Wrap a Paddle ``train_step`` callable with opt-in CUDA Graph execution."""
    if trainable_variables is None:
        trainable_variables = (
            list(model.net.parameters()) + model.external_trainable_variables
        )

    def train_step(inputs, targets, auxiliary_vars):
        from ... import config  # pylint: disable=import-outside-toplevel

        if config.cuda_graph:
            if _get_cuda_place() is None:
                invalidate_model_graph(model, release_static=True)
            else:
                runner = _get_or_create_runner(
                    model,
                    trainable_variables,
                    outputs_losses_train,
                    input_stop_gradient=input_stop_gradient,
                )
                if runner is not None:
                    _, need_clear_grad = runner.run(inputs, targets, auxiliary_vars)
                    model.opt.step()
                    if need_clear_grad:
                        model.opt.clear_grad(set_to_zero=False)
                    if model.lr_scheduler is not None:
                        model.lr_scheduler.step()
                    if runner.incompatible_reason:
                        warn_incompatible(runner.incompatible_reason)
                        _set_model_incompatible(model, True)
                        invalidate_model_graph(model, release_static=True)
                    return
        elif getattr(model, "_cuda_graph_runner", None) is not None:
            invalidate_model_graph(model, release_static=True)
        eager_train_step(inputs, targets, auxiliary_vars)

    return train_step
