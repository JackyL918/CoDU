from scipy.optimize import minimize
import numpy as np
from .anchors import (
    anchor_alignment_score_gradient,
    anchor_centered_trace_and_gradient,
)
from .config import (
    ANCHOR_MIN_CENTERED_TRACE,
    WEIGHT_FTOL,
    WEIGHT_MAX_ITER,
    WEIGHT_SPG_FEATURE_THRESHOLD,
)
from .partition import (
    logdet_psd,
)
from .simplex import (
    _optimize_simplex_spg,
)


def weight_objective_and_gradient(params, w, D, B_all, F, Q, align_context):
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < -1e-10):
        return (1e+100, np.zeros_like(w))
    w_safe = np.maximum(w, 0.0)
    w_beta = w_safe ** params.beta
    within = float(np.dot(w_beta, D))
    if params.beta == 1.0:
        grad_within = D.copy()
    else:
        grad_within = params.beta * w_safe ** (params.beta - 1.0) * D
    if params.gamma == 0.0:
        logdet_val = 0.0
        grad_logdet = np.zeros_like(w_safe)
    else:
        B_mix = np.tensordot(w_safe, B_all, axes=(0, 0))
        B_mix = 0.5 * (B_mix + B_mix.T)
        c = B_mix.shape[0]
        M = np.eye(c) + params.tau * B_mix
        (sign, logdet_val) = np.linalg.slogdet(M)
        if sign <= 0 or not np.isfinite(logdet_val):
            return (1e+100, np.zeros_like(w_safe))
        M_inv = np.linalg.inv(M)
        gains = np.einsum('ij,lji->l', M_inv, B_all)
        grad_logdet = -params.gamma * params.tau * gains
    align, align_grad = 0.0, np.zeros_like(w_safe)
    if params.rho != 0.0:
        (align, align_grad) = anchor_alignment_score_gradient(w_safe, F, Q, align_context, gradient=True, safe_for_optimizer=True)
    raw_obj = within - params.gamma * logdet_val - params.rho * align
    raw_grad = grad_within + grad_logdet - params.rho * align_grad
    obj = params.scale * raw_obj
    grad = params.scale * raw_grad
    return (float(obj), grad)


def weight_objective_value(params, w, D, B_all, F, Q, align_context):
    w = np.asarray(w, dtype=np.float64)
    if np.any(w < -1e-10):
        return float('inf')
    w_safe = np.maximum(w, 0.0)
    within = float(np.dot(w_safe ** params.beta, D))
    if params.gamma == 0.0:
        logdet_val = 0.0
    else:
        B_mix = np.tensordot(w_safe, B_all, axes=(0, 0))
        B_mix = 0.5 * (B_mix + B_mix.T)
        M = np.eye(B_mix.shape[0]) + params.tau * B_mix
        (sign, logdet_val) = np.linalg.slogdet(M)
        if sign <= 0 or not np.isfinite(logdet_val):
            return float('inf')
    align = 0.0
    if params.rho != 0.0:
        (scale, _) = anchor_centered_trace_and_gradient(w_safe, align_context, gradient=False)
        if scale < ANCHOR_MIN_CENTERED_TRACE:
            return float('inf')
        (align, _) = anchor_alignment_score_gradient(w_safe, F, Q, align_context, gradient=False, safe_for_optimizer=False)
    raw_obj = within - params.gamma * logdet_val - params.rho * align
    return float(params.scale * raw_obj)


def _resolved_weight_optimizer(active_count):
    return 'spg' if active_count >= WEIGHT_SPG_FEATURE_THRESHOLD else 'slsqp'


def evaluate_weight_objective_parts(params, w, D, B_all, F, Q, align_context):
    w = np.asarray(w, dtype=np.float64)
    w_safe = np.maximum(w, 0.0)
    within = float(np.dot(w_safe ** params.beta, D))
    if params.gamma == 0.0:
        ld = 0.0
    else:
        B_mix = np.tensordot(w_safe, B_all, axes=(0, 0))
        B_mix = 0.5 * (B_mix + B_mix.T)
        ld = logdet_psd(B_mix, params.tau)
    alignment = 0.0
    if params.rho != 0.0:
        (alignment, _) = anchor_alignment_score_gradient(w_safe, F, Q, align_context, gradient=False)
    rho_alignment = params.rho * alignment
    raw_obj = within - params.gamma * ld - rho_alignment
    gamma_logdet = params.gamma * ld
    ratio = abs(gamma_logdet) / (abs(within) + 1e-300)
    scaled_obj = params.scale * raw_obj
    return {
        'objective': float(scaled_obj),
        'raw_objective': float(raw_obj),
        'objective_scale': float(params.scale),
        'within': float(within),
        'scaled_within': float(params.scale * within),
        'logdet': float(ld),
        'gamma_logdet': float(gamma_logdet),
        'scaled_gamma_logdet': float(params.scale * gamma_logdet),
        'logdet_within_ratio': float(ratio),
        'alignment': alignment,
        'rho_alignment': float(rho_alignment),
        'scaled_rho_alignment': float(params.scale * rho_alignment),
    }


def optimize_weights(params, D, B_all, active, w_previous, F, Q, align_context):
    active_idx = np.flatnonzero(active)
    m = len(active_idx)
    if m == 1:
        w = np.zeros_like(D)
        w[active_idx[0]] = 1.0
        return w
    all_active = m == D.shape[0] and np.array_equal(active_idx, np.arange(D.shape[0]))
    if all_active:
        D_a = D
        B_a = B_all
    else:
        D_a = D[active_idx]
        B_a = B_all[active_idx]
    if params.rho != 0.0:
        n_anchors = int(align_context['n_anchors'])
        link_count = int(align_context.get('link_count', n_anchors))
        if link_count < n_anchors:
            if 'support_indices' not in align_context:
                raise RuntimeError('Finite-link w-step requires refreshed frozen support')
            if all_active:
                selected_a = align_context['selected_distance']
            else:
                selected_a = np.ascontiguousarray(align_context['selected_distance'][:, :, active_idx])
            context_a = {'selected_distance': selected_a, 'selected_distance_flat': selected_a.reshape(-1, selected_a.shape[2]), 'support_indices': align_context['support_indices'], 'temperature': align_context['temperature'], 'link_count': link_count, 'n_anchors': n_anchors}
        else:
            if all_active:
                scaled_data_a = align_context['scaled_data']
                scaled_anchors_a = align_context['scaled_anchors']
            else:
                scaled_data_a = np.ascontiguousarray(align_context['scaled_data'][:, active_idx])
                scaled_anchors_a = np.ascontiguousarray(align_context['scaled_anchors'][:, active_idx])
            context_a = {'scaled_data': scaled_data_a, 'scaled_anchors': scaled_anchors_a, 'temperature': align_context['temperature'], 'link_count': link_count, 'n_anchors': n_anchors}
    else:
        context_a = None
    if params.gamma == 0.0 and params.rho == 0.0:
        w = np.zeros_like(D, dtype=np.float64)
        if params.beta > 1.0:
            zero_mask = D_a <= 1e-15
            if np.any(zero_mask):
                x = np.zeros(m, dtype=np.float64)
                x[zero_mask] = 1.0 / np.sum(zero_mask)
            else:
                log_score = -np.log(D_a) / (params.beta - 1.0)
                log_score -= np.max(log_score)
                x = np.exp(log_score)
                x /= np.sum(x)
        elif params.beta == 1.0:
            d_min = np.min(D_a)
            winners = np.isclose(D_a, d_min, rtol=1e-12, atol=1e-15)
            x = np.zeros(m, dtype=np.float64)
            x[winners] = 1.0 / np.sum(winners)
        else:
            raise ValueError('BETA must be >= 1 for the clean formulation.')
        w[active_idx] = x
        return w
    previous = np.asarray(w_previous[active_idx], dtype=np.float64)
    if np.sum(previous) <= 1e-15:
        x0 = np.full(m, 1.0 / m)
    else:
        x0 = np.maximum(previous, 0.0)
        x0 /= np.sum(x0)

    def fun_jac(v):
        if params.rho != 0.0:
            (scale, _) = anchor_centered_trace_and_gradient(v, context_a, gradient=False)
            if scale < ANCHOR_MIN_CENTERED_TRACE:
                diff = np.asarray(v, dtype=np.float64) - x0
                penalty = 1000000.0 + 10000.0 * float(np.dot(diff, diff))
                penalty_grad = 20000.0 * diff
                return (penalty, penalty_grad)
        return weight_objective_and_gradient(params, v, D_a, B_a, F, Q, context_a)

    def fun_only(v):
        return weight_objective_value(params, v, D_a, B_a, F, Q, context_a)
    optimizer_mode = _resolved_weight_optimizer(m)
    if optimizer_mode == 'spg':
        (best_x, spg_info) = _optimize_simplex_spg(x0, fun_jac, fun_only)
        f0 = float(spg_info.get('initial_objective', np.inf))
        fbest = float(spg_info.get('objective', np.inf))
        if not np.isfinite(fbest) or fbest > f0 + 1e-10 * max(1.0, abs(f0)):
            best_x = x0.copy()
        w = np.zeros_like(D, dtype=np.float64)
        w[active_idx] = best_x
        return w
    constraints = [{'type': 'eq', 'fun': lambda v: np.sum(v) - 1.0, 'jac': lambda v: np.ones_like(v)}]
    if params.rho != 0.0:

        def anchor_domain_fun(v):
            (scale, _) = anchor_centered_trace_and_gradient(v, context_a, gradient=False)
            return scale - ANCHOR_MIN_CENTERED_TRACE

        def anchor_domain_jac(v):
            (_, g) = anchor_centered_trace_and_gradient(v, context_a, gradient=True)
            return g
        constraints.append({'type': 'ineq', 'fun': anchor_domain_fun, 'jac': anchor_domain_jac})
    bounds = [(0.0, 1.0) for _ in range(m)]
    best_x = x0.copy()
    initial_objective = float(fun_jac(x0)[0])
    result = minimize(fun_jac, x0, jac=True, method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': WEIGHT_MAX_ITER, 'ftol': WEIGHT_FTOL, 'disp': False})
    candidate = np.maximum(result.x, 0.0)
    candidate_sum = np.sum(candidate)
    if candidate_sum > 1e-15:
        candidate /= candidate_sum
        feasible = True
        if params.rho != 0.0:
            (candidate_scale, _) = anchor_centered_trace_and_gradient(candidate, context_a, gradient=False)
            feasible = candidate_scale >= ANCHOR_MIN_CENTERED_TRACE
        if feasible and fun_jac(candidate)[0] < initial_objective:
            best_x = candidate
    w = np.zeros_like(D, dtype=np.float64)
    w[active_idx] = best_x
    return w
