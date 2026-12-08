import numpy as np
import time
from .config import (
    ANCHOR_COUNT,
    ANCHOR_FEATURE_BLOCK_SIZE,
    ANCHOR_LINK_COUNT,
    ANCHOR_MASS_EPS,
    ANCHOR_MIN_CENTERED_TRACE,
    ANCHOR_SEED,
    ANCHOR_SELECTED_DTYPE,
    ANCHOR_SIGMA_SCALE,
    ANCHOR_TEMPERATURE,
)


class AnchorKernel:
    def __init__(self, Z, mass, scale):
        self.Z = Z
        self.inv_mass = np.divide(1.0, mass, out=np.zeros_like(mass, dtype=np.float64), where=np.asarray(mass) > ANCHOR_MASS_EPS)
        self.scale = float(scale)

    def __matmul__(self, rhs):
        v = self.Z.T @ rhs
        if v.ndim == 1:
            v *= self.inv_mass / self.scale
        else:
            v *= (self.inv_mass / self.scale)[:, None]
        result = self.Z @ v
        result -= np.mean(rhs, axis=0, keepdims=True) / self.scale
        return result


class SparseAnchorKernel:
    def __init__(self, support, values, mass, scale, n_anchors):
        self.support = np.asarray(support, dtype=np.int64)
        self.values = np.asarray(values, dtype=np.float64)
        self.n_anchors = int(n_anchors)
        self.inv_mass = np.divide(1.0, np.asarray(mass, dtype=np.float64), out=np.zeros(self.n_anchors, dtype=np.float64), where=np.asarray(mass, dtype=np.float64) > ANCHOR_MASS_EPS)
        self.scale = float(scale)

    def _zt_rhs(self, rhs):
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        one_dim = rhs_arr.ndim == 1
        if one_dim:
            rhs_arr = rhs_arr[:, None]
        idx = self.support.reshape(-1)
        z = self.values
        out = np.empty((self.n_anchors, rhs_arr.shape[1]), dtype=np.float64)
        for q in range(rhs_arr.shape[1]):
            out[:, q] = np.bincount(idx, weights=(z * rhs_arr[:, q, None]).reshape(-1), minlength=self.n_anchors)
        return out[:, 0] if one_dim else out

    def __matmul__(self, rhs):
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        one_dim = rhs_arr.ndim == 1
        rhs_2d = rhs_arr[:, None] if one_dim else rhs_arr
        v = self._zt_rhs(rhs_2d)
        v *= (self.inv_mass / self.scale)[:, None]
        result = np.sum(self.values[:, :, None] * v[self.support], axis=1)
        result -= np.mean(rhs_2d, axis=0, keepdims=True) / self.scale
        return result[:, 0] if one_dim else result


def _resolved_anchor_link_count(m):
    k = int(ANCHOR_LINK_COUNT)
    if k <= 0:
        raise ValueError('ANCHOR_LINK_COUNT must be positive')
    return int(min(k, m))


def _clear_anchor_state_cache(context):
    context.pop('_state_cache_w', None)
    context.pop('_state_cache_value', None)


def _finite_anchor_links(context):
    return int(context.get('link_count', context.get('n_anchors', 0))) < int(context.get('n_anchors', context.get('link_count', 0)))


def clone_anchor_context(context, preserve_support=True):
    cloned = {key: value for (key, value) in context.items() if not key.startswith('_state_cache') and key not in ('support_indices', 'selected_distance', 'selected_distance_flat')}
    if preserve_support and 'support_indices' in context:
        cloned['support_indices'] = context['support_indices']
    return cloned


def make_anchor_context(X, sigmas, active, seed=ANCHOR_SEED):
    X = np.asarray(X, dtype=np.float64)
    sigmas = np.asarray(sigmas, dtype=np.float64).copy()
    active = np.asarray(active, dtype=bool)
    if ANCHOR_TEMPERATURE <= 0 or not np.isfinite(ANCHOR_TEMPERATURE):
        raise ValueError('ANCHOR_TEMPERATURE must be positive')
    if ANCHOR_SIGMA_SCALE <= 0 or not np.isfinite(ANCHOR_SIGMA_SCALE):
        raise ValueError('ANCHOR_SIGMA_SCALE must be positive')
    sigmas[~active] = 1.0
    if not np.all(np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError('Invalid anchor sigmas')
    (n, p) = X.shape
    m = min(n, int(ANCHOR_COUNT))
    if m < 2:
        raise ValueError('Need at least two anchors')
    link_count = _resolved_anchor_link_count(m)
    indices = np.random.default_rng(seed).choice(n, size=m, replace=False)
    A = X[indices].copy()
    denom = np.sqrt(2.0) * sigmas * float(ANCHOR_SIGMA_SCALE)
    scaled_data = np.ascontiguousarray(X / denom[None, :], dtype=np.float64)
    scaled_anchors = np.ascontiguousarray(A / denom[None, :], dtype=np.float64)
    if np.any(~active):
        scaled_data[:, ~active] = 0.0
        scaled_anchors[:, ~active] = 0.0
    old_bytes = n * m * p * np.dtype(np.float64).itemsize
    new_bytes = (n * p + m * p) * np.dtype(np.float64).itemsize
    return {'scaled_data': scaled_data, 'scaled_anchors': scaled_anchors, 'temperature': float(ANCHOR_TEMPERATURE), 'indices': indices, 'anchors': A, 'active': active, 'link_count': link_count, 'n_anchors': m}


def _anchor_weighted_distance(w, context):
    Z = context['scaled_data']
    A = context['scaled_anchors']
    w = np.asarray(w, dtype=np.float64)
    if w.size != Z.shape[1]:
        raise ValueError('Anchor weight dimension mismatch')
    row_norm = np.einsum('np,np,p->n', Z, Z, w, optimize=True)
    anchor_norm = np.einsum('mp,mp,p->m', A, A, w, optimize=True)
    Zw = Z * w[None, :]
    weighted_distance = row_norm[:, None] + anchor_norm[None, :] - 2.0 * (Zw @ A.T)
    np.maximum(weighted_distance, 0.0, out=weighted_distance)
    return np.asarray(weighted_distance, dtype=np.float64)


def _cache_full_weighted_distance(context, w, weighted_distance):
    context['_full_distance_cache_w'] = np.asarray(w, dtype=np.float64).copy()
    context['_full_distance_cache_value'] = np.asarray(weighted_distance, dtype=np.float64)


def _anchor_weighted_distance_cached(w, context):
    w = np.asarray(w, dtype=np.float64)
    cw = context.get('_full_distance_cache_w')
    cv = context.get('_full_distance_cache_value')
    if cw is not None and cv is not None and np.array_equal(cw, w):
        return cv
    value = _anchor_weighted_distance(w, context)
    _cache_full_weighted_distance(context, w, value)
    return value


def _topk_support_from_weighted_distance(weighted_distance, k):
    weighted_distance = np.asarray(weighted_distance, dtype=np.float64)
    topk = np.argpartition(weighted_distance, kth=k - 1, axis=1)[:, :k]
    selected = np.take_along_axis(weighted_distance, topk, axis=1)
    order = np.argsort(selected, axis=1, kind='stable')
    topk = np.take_along_axis(topk, order, axis=1)
    selected = np.take_along_axis(selected, order, axis=1)
    return (np.ascontiguousarray(topk, dtype=np.int64), np.ascontiguousarray(selected))


def _anchor_softmax_state_from_weighted_topk(selected_weighted, support, n_anchors, temperature):
    selected_weighted = np.asarray(selected_weighted, dtype=np.float64)
    support = np.asarray(support, dtype=np.int64)
    logits = -selected_weighted / float(temperature)
    logits -= logits.max(axis=1, keepdims=True)
    Z = np.exp(logits)
    row_sum = Z.sum(axis=1, keepdims=True)
    if np.any(~np.isfinite(row_sum)) or np.any(row_sum <= 0.0):
        raise FloatingPointError('Invalid frozen-support anchor softmax row sum')
    Z /= row_sum
    idx = support.reshape(-1)
    mass = np.bincount(idx, weights=Z.reshape(-1), minlength=int(n_anchors)).astype(np.float64)
    inv_mass = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > ANCHOR_MASS_EPS)
    scale = float(np.sum(Z * Z * inv_mass[support]) - 1.0)
    if scale < 0.0 and scale > -1e-12:
        scale = 0.0
    if not np.isfinite(scale):
        raise FloatingPointError('Non-finite anchor centered-trace scale')
    return (Z, mass, inv_mass, scale)


def materialize_anchor_support(context):
    if 'support_indices' not in context:
        return
    support = np.asarray(context['support_indices'], dtype=np.int64)
    Z = context['scaled_data']
    A = context['scaled_anchors']
    (n, p) = Z.shape
    k = support.shape[1]
    selected_distance = np.empty((n, k, p), dtype=ANCHOR_SELECTED_DTYPE)
    block = max(1, int(ANCHOR_FEATURE_BLOCK_SIZE))
    for start_col in range(0, p, block):
        end_col = min(start_col + block, p)
        Zb = Z[:, start_col:end_col]
        for q in range(k):
            Ab = A[support[:, q], start_col:end_col]
            diff = Zb - Ab
            selected_distance[:, q, start_col:end_col] = (diff * diff).astype(ANCHOR_SELECTED_DTYPE, copy=False)
    context['selected_distance'] = np.ascontiguousarray(selected_distance)
    context['selected_distance_flat'] = context['selected_distance'].reshape(-1, p)


def refresh_anchor_support(context, w, weighted_distance=None, materialize=True):
    m = int(context['n_anchors'])
    k = min(max(int(context.get('link_count', m)), 1), m)
    _clear_anchor_state_cache(context)
    if k >= m:
        context.pop('support_indices', None)
        context.pop('selected_distance', None)
        context.pop('selected_distance_flat', None)
        return {'elapsed': 0.0, 'changed_fraction': 0.0, 'link_count': m}
    t0 = time.perf_counter()
    if weighted_distance is None:
        weighted_distance = _anchor_weighted_distance_cached(w, context)
    else:
        weighted_distance = np.asarray(weighted_distance, dtype=np.float64)
        expected = (context['scaled_data'].shape[0], m)
        if weighted_distance.shape != expected:
            raise ValueError(f'weighted_distance shape {weighted_distance.shape} != {expected}')
        _cache_full_weighted_distance(context, w, weighted_distance)
    (topk, selected_weighted) = _topk_support_from_weighted_distance(weighted_distance, k)
    old = context.get('support_indices')
    if old is None or old.shape != topk.shape:
        changed_fraction = 1.0
    else:
        changed_fraction = float(np.mean(np.any(old != topk, axis=1)))
    context['support_indices'] = topk
    if materialize:
        materialize_anchor_support(context)
    else:
        context.pop('selected_distance', None)
        context.pop('selected_distance_flat', None)
    state = _anchor_softmax_state_from_weighted_topk(selected_weighted, topk, m, context['temperature'])
    context['_state_cache_w'] = np.asarray(w, dtype=np.float64).copy()
    context['_state_cache_value'] = state
    elapsed = time.perf_counter() - t0
    return {'elapsed': float(elapsed), 'changed_fraction': changed_fraction, 'link_count': k}


def _selected_anchor_weighted_distance(w, context):
    dist = context['selected_distance']
    w = np.asarray(w, dtype=np.float64)
    w_local = np.asarray(w, dtype=dist.dtype)
    flat = context.get('selected_distance_flat')
    if flat is None or flat.shape[1] != w.size:
        flat = dist.reshape(-1, dist.shape[2])
        context['selected_distance_flat'] = flat
    out = (flat @ w_local).reshape(dist.shape[0], dist.shape[1])
    return np.asarray(out, dtype=np.float64)


def _anchor_gradient_from_matrix(H, context):
    H = np.asarray(H, dtype=np.float64)
    if 'support_indices' in context and 'selected_distance' in context:
        dist = context['selected_distance']
        H_local = np.asarray(H, dtype=dist.dtype)
        flat = context.get('selected_distance_flat')
        if flat is None:
            flat = dist.reshape(-1, dist.shape[2])
            context['selected_distance_flat'] = flat
        grad = flat.T @ H_local.reshape(-1)
        return -np.asarray(grad, dtype=np.float64) / context['temperature']
    Z = context['scaled_data']
    A = context['scaled_anchors']
    if H.shape != (Z.shape[0], A.shape[0]):
        raise ValueError(f'Anchor gradient matrix has shape {H.shape}; expected {(Z.shape[0], A.shape[0])}')
    row_sum = np.sum(H, axis=1)
    col_sum = np.sum(H, axis=0)
    p = Z.shape[1]
    grad = np.zeros(p, dtype=np.float64)
    block = max(1, int(ANCHOR_FEATURE_BLOCK_SIZE))
    for start_col in range(0, p, block):
        end_col = min(start_col + block, p)
        Zb = Z[:, start_col:end_col]
        Ab = A[:, start_col:end_col]
        term_row = np.einsum('nb,nb,n->b', Zb, Zb, row_sum, optimize=True)
        term_anchor = np.einsum('mb,mb,m->b', Ab, Ab, col_sum, optimize=True)
        HA = H @ Ab
        term_cross = np.einsum('nb,nb->b', Zb, HA, optimize=True)
        grad[start_col:end_col] = term_row + term_anchor - 2.0 * term_cross
    return -grad / context['temperature']


def _sparse_zt_rhs(Zs, support, rhs, n_anchors):
    rhs = np.asarray(rhs, dtype=np.float64)
    one_dim = rhs.ndim == 1
    rhs2 = rhs[:, None] if one_dim else rhs
    idx = support.reshape(-1)
    out = np.empty((n_anchors, rhs2.shape[1]), dtype=np.float64)
    for q in range(rhs2.shape[1]):
        out[:, q] = np.bincount(idx, weights=(Zs * rhs2[:, q, None]).reshape(-1), minlength=n_anchors)
    return out[:, 0] if one_dim else out


def _anchor_softmax_state(w, context):
    w = np.asarray(w, dtype=np.float64)
    cw = context.get('_state_cache_w')
    cv = context.get('_state_cache_value')
    if cw is not None and cv is not None and np.array_equal(cw, w):
        return cv
    m = int(context.get('n_anchors', 0))
    k = min(max(int(context.get('link_count', m)), 1), m)
    if k < m:
        if 'support_indices' not in context or 'selected_distance' not in context:
            refresh_anchor_support(context, w, materialize=False)
            cw = context.get('_state_cache_w')
            cv = context.get('_state_cache_value')
            if cw is not None and cv is not None and np.array_equal(cw, w):
                return cv
            materialize_anchor_support(context)
        support = context['support_indices']
        selected_distance = _selected_anchor_weighted_distance(w, context)
        logits = -selected_distance / context['temperature']
        logits -= logits.max(axis=1, keepdims=True)
        Z = np.exp(logits)
        row_sum = Z.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(row_sum)) or np.any(row_sum <= 0.0):
            raise FloatingPointError('Invalid frozen-support anchor softmax row sum')
        Z /= row_sum
        idx = support.reshape(-1)
        mass = np.bincount(idx, weights=Z.reshape(-1), minlength=m).astype(np.float64)
        inv_mass = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > ANCHOR_MASS_EPS)
        scale = float(np.sum(Z * Z * inv_mass[support]) - 1.0)
        if scale < 0.0 and scale > -1e-12:
            scale = 0.0
    else:
        weighted_distance = _anchor_weighted_distance(w, context)
        logits = -weighted_distance / context['temperature']
        logits -= logits.max(axis=1, keepdims=True)
        Z = np.exp(logits)
        row_sum = Z.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(row_sum)) or np.any(row_sum <= 0.0):
            raise FloatingPointError('Invalid anchor softmax row sum')
        Z /= row_sum
        mass = Z.sum(axis=0)
        inv_mass = np.divide(1.0, mass, out=np.zeros_like(mass, dtype=np.float64), where=mass > ANCHOR_MASS_EPS)
        scale = float(np.sum(Z * Z * inv_mass[None, :]) - 1.0)
        if scale < 0.0 and scale > -1e-12:
            scale = 0.0
    if not np.isfinite(scale):
        raise FloatingPointError('Non-finite anchor centered-trace scale')
    value = (Z, mass, inv_mass, scale)
    context['_state_cache_w'] = w.copy()
    context['_state_cache_value'] = value
    return value


def anchor_centered_trace_and_gradient(w, context, gradient=True):
    (Z, mass, inv_mass, scale) = _anchor_softmax_state(w, context)
    if not gradient:
        return (float(scale), None)
    if 'support_indices' in context:
        support = context['support_indices']
        m = int(context['n_anchors'])
        idx = support.reshape(-1)
        r = np.bincount(idx, weights=(Z * Z).reshape(-1), minlength=m)
        G = 2.0 * Z * inv_mass[support] - (r * inv_mass * inv_mass)[support]
        G -= np.sum(Z * G, axis=1, keepdims=True)
        H = Z * G
    else:
        r = np.sum(Z * Z, axis=0)
        G = 2.0 * Z * inv_mass[None, :] - (r * inv_mass * inv_mass)[None, :]
        G -= np.sum(Z * G, axis=1, keepdims=True)
        H = Z * G
    grad = _anchor_gradient_from_matrix(H, context)
    return (float(scale), np.asarray(grad, dtype=np.float64))


def anchor_alignment_kernel(w, context):
    Z, mass, _, scale = _anchor_softmax_state(w, context)
    if scale < ANCHOR_MIN_CENTERED_TRACE:
        raise FloatingPointError(
            f'Degenerate centered-trace anchor graph: scale={scale:.3e} < {ANCHOR_MIN_CENTERED_TRACE:.3e}',
        )
    if 'support_indices' in context:
        return SparseAnchorKernel(context['support_indices'], Z, mass, scale, context['n_anchors'])
    return AnchorKernel(Z, mass, scale)


def anchor_alignment_score_gradient(w, F, Q, context, gradient=True, safe_for_optimizer=False):
    (Z, mass, inv_mass, raw_scale) = _anchor_softmax_state(w, context)
    if safe_for_optimizer:
        scale = max(raw_scale, 0.5 * ANCHOR_MIN_CENTERED_TRACE)
    else:
        if raw_scale < ANCHOR_MIN_CENTERED_TRACE:
            raise FloatingPointError(f'Degenerate centered-trace anchor graph: scale={raw_scale:.3e} < {ANCHOR_MIN_CENTERED_TRACE:.3e}')
        scale = raw_scale
    if 'support_indices' in context:
        support = context['support_indices']
        m = int(context['n_anchors'])
        A = _sparse_zt_rhs(Z, support, F, m)
        B = _sparse_zt_rhs(Z, support, Q, m)
        t = np.einsum('mc,mc->m', A, B)
        unnorm = float(np.dot(t, inv_mass))
        unnorm -= float(np.dot(np.sum(F, axis=0), np.sum(Q, axis=0)) / Z.shape[0])
        score = float(unnorm / scale)
        if not gradient:
            return (score, None)
        Binv = B * inv_mass[:, None]
        Ainv = A * inv_mass[:, None]
        G = np.sum(F[:, None, :] * Binv[support], axis=2) + np.sum(Q[:, None, :] * Ainv[support], axis=2) - (t * inv_mass * inv_mass)[support]
        idx = support.reshape(-1)
        r = np.bincount(idx, weights=(Z * Z).reshape(-1), minlength=m)
        G -= score * (2.0 * Z * inv_mass[support] - (r * inv_mass * inv_mass)[support])
        G /= scale
        G -= np.sum(Z * G, axis=1, keepdims=True)
        grad = _anchor_gradient_from_matrix(Z * G, context)
        return (score, np.asarray(grad, dtype=np.float64))
    A = Z.T @ F
    B = Z.T @ Q
    t = np.einsum('mc,mc->m', A, B)
    unnorm = float(np.dot(t, inv_mass))
    unnorm -= float(np.dot(np.sum(F, axis=0), np.sum(Q, axis=0)) / Z.shape[0])
    score = float(unnorm / scale)
    if not gradient:
        return (score, None)
    G = F @ (B * inv_mass[:, None]).T + Q @ (A * inv_mass[:, None]).T - (t * inv_mass * inv_mass)[None, :]
    r = np.sum(Z * Z, axis=0)
    G -= score * (2.0 * Z * inv_mass[None, :] - (r * inv_mass * inv_mass)[None, :])
    G /= scale
    G -= np.sum(Z * G, axis=1, keepdims=True)
    grad = _anchor_gradient_from_matrix(Z * G, context)
    return (score, np.asarray(grad, dtype=np.float64))
