import numpy as np
from sklearn.cluster import KMeans

from .anchors import (
    _anchor_weighted_distance,
    _anchor_weighted_distance_cached,
    _finite_anchor_links,
    anchor_alignment_kernel,
    clone_anchor_context,
    make_anchor_context,
    materialize_anchor_support,
    refresh_anchor_support,
)
from .config import (
    ANCHOR_BACKTRACK_FACTORS,
    ANCHOR_TRUE_OBJECTIVE_TOL,
    MAX_LABEL_SWEEPS,
    MAX_OUTER_ITER,
    OUTER_OBJECTIVE_TOL,
    WEIGHT_CHANGE_TOL,
)
from .partition import (
    alignment_value,
    compute_feature_statistics_nystrom,
    normalized_indicator,
    optimize_F,
    optimize_labels_exact_nystrom,
)
from .weights import (
    evaluate_weight_objective_parts,
    optimize_weights,
)


def initialize_labels(X, c, seed):
    model = KMeans(n_clusters=c, n_init=20, random_state=seed)
    return model.fit_predict(X).astype(np.int64)


def fit_model(
    params, X, factors, feature_traces, active, c, seed,
    sigmas=None, initial_labels=None, shared_align_context=None,
):
    rng = np.random.default_rng(seed)
    if initial_labels is None:
        labels = initialize_labels(X, c, seed)
    else:
        labels = np.asarray(initial_labels, dtype=np.int64).copy()
        if labels.shape != (X.shape[0],):
            raise ValueError('initial_labels has wrong shape')
        if np.any(np.bincount(labels, minlength=c) == 0):
            raise ValueError('initial_labels contains an empty cluster')
    p = X.shape[1]
    weights = np.zeros(p, dtype=np.float64)
    active_count = int(np.sum(active))
    weights[active] = 1.0 / active_count
    F = normalized_indicator(labels, c)
    neighbor_search_seconds = 0.0
    neighbor_refreshes = 0
    accepted_backtracks = 0
    if params.rho != 0.0 and shared_align_context is not None:
        align_context = clone_anchor_context(shared_align_context, preserve_support=False)
    elif params.rho != 0.0:
        align_context = make_anchor_context(X, sigmas, active)
    else:
        align_context = None
    finite_links = align_context is not None and _finite_anchor_links(align_context)
    if finite_links:
        info = refresh_anchor_support(align_context, weights, materialize=False)
        neighbor_search_seconds += info['elapsed']
        neighbor_refreshes += 1
    Q = normalized_indicator(labels, c)
    D, B_all = compute_feature_statistics_nystrom(factors, feature_traces, labels, c)
    parts = evaluate_weight_objective_parts(params, weights, D, B_all, F, Q, align_context)
    previous_obj = parts['objective']
    history = [previous_obj]
    for _ in range(MAX_OUTER_ITER):
        old_labels = labels.copy()
        old_weights = weights.copy()
        old_F = F.copy()
        old_align_context = (
            clone_anchor_context(align_context, preserve_support=True) if align_context is not None else None
        )
        if params.rho != 0:
            K_align = anchor_alignment_kernel(weights, align_context)
        else:
            K_align = None
        labels, _, _, _, _, _, cluster_sums = optimize_labels_exact_nystrom(
            params, factors, feature_traces, weights, labels, c, F, rng, MAX_LABEL_SWEEPS, K_align,
        )
        changed = int(np.sum(labels != old_labels))
        Q = normalized_indicator(labels, c)
        if params.rho != 0.0:
            align_before = alignment_value(K_align, Q, F)
            F_candidate = optimize_F(K_align, Q)
            align_after = alignment_value(K_align, Q, F_candidate)
            if align_after + 1e-09 < align_before:
                raise AssertionError('SVD F-step decreased alignment')
            F = F_candidate
        else:
            F = Q
        del K_align
        D, B_all = compute_feature_statistics_nystrom(factors, feature_traces, labels, c, cluster_sums)
        before_w = evaluate_weight_objective_parts(params, old_weights, D, B_all, F, Q, align_context)
        if finite_links and 'selected_distance' not in align_context:
            materialize_anchor_support(align_context)
        candidate_weights = optimize_weights(params, D, B_all, active, old_weights, F, Q, align_context)
        if finite_links:
            delta_w = candidate_weights - old_weights
            candidate_change = float(np.max(np.abs(delta_w)))
            if candidate_change <= 1e-15:
                weights = old_weights
                parts = before_w
            else:
                accepted = False
                accepted_alpha = 0.0
                accepted_context = align_context
                old_full_distance = _anchor_weighted_distance_cached(old_weights, align_context)
                candidate_full_distance = _anchor_weighted_distance(candidate_weights, align_context)
                delta_full_distance = candidate_full_distance - old_full_distance
                for alpha in ANCHOR_BACKTRACK_FACTORS:
                    alpha = float(alpha)
                    trial_weights = old_weights + alpha * delta_w
                    trial_weights[~active] = 0.0
                    linear_distance_valid = True
                    min_trial = float(np.min(trial_weights[active]))
                    s_trial = float(np.sum(trial_weights[active]))
                    if min_trial < -1e-12 or s_trial <= 1e-15:
                        trial_weights = np.maximum(trial_weights, 0.0)
                        s_trial = float(np.sum(trial_weights[active]))
                        if s_trial <= 1e-15:
                            continue
                        trial_weights[active] /= s_trial
                        trial_weights[~active] = 0.0
                        linear_distance_valid = False
                    elif abs(s_trial - 1.0) > 1e-12:
                        trial_weights[active] /= s_trial
                        linear_distance_valid = False
                    if linear_distance_valid:
                        trial_full_distance = old_full_distance + alpha * delta_full_distance
                    else:
                        trial_full_distance = None
                    trial_context = clone_anchor_context(align_context, preserve_support=False)
                    info = refresh_anchor_support(
                        trial_context, trial_weights, weighted_distance=trial_full_distance, materialize=False,
                    )
                    neighbor_search_seconds += info['elapsed']
                    neighbor_refreshes += 1
                    try:
                        trial_parts = evaluate_weight_objective_parts(
                            params, trial_weights, D, B_all, F, Q, trial_context,
                        )
                    except FloatingPointError:
                        continue
                    if trial_parts['objective'] <= before_w['objective'] + ANCHOR_TRUE_OBJECTIVE_TOL:
                        weights = trial_weights
                        parts = trial_parts
                        accepted_context = trial_context
                        accepted_alpha = alpha
                        accepted = True
                        break
                if accepted:
                    align_context = accepted_context
                    if accepted_alpha < 1.0:
                        accepted_backtracks += 1
                else:
                    weights = old_weights
                    parts = before_w
                    align_context = old_align_context
        else:
            candidate_parts = evaluate_weight_objective_parts(
                params, candidate_weights, D, B_all, F, Q, align_context,
            )
            if candidate_parts['objective'] > before_w['objective'] + 1e-09:
                weights = old_weights
                parts = before_w
            else:
                weights = candidate_weights
                parts = candidate_parts
        objective = parts['objective']
        if objective > previous_obj + 2e-08 * max(1.0, abs(previous_obj)):
            (labels, weights, F) = (old_labels, old_weights, old_F)
            align_context = old_align_context
            Q = normalized_indicator(labels, c)
            break
        history.append(objective)
        delta = float(np.max(np.abs(weights - old_weights)))
        relative = abs(previous_obj - objective) / max(1.0, abs(previous_obj))
        previous_obj = objective
        if changed == 0 and delta < WEIGHT_CHANGE_TOL and (relative < OUTER_OBJECTIVE_TOL):
            break
    D, B_all = compute_feature_statistics_nystrom(factors, feature_traces, labels, c)
    Q = normalized_indicator(labels, c)
    parts = evaluate_weight_objective_parts(params, weights, D, B_all, F, Q, align_context)
    if not np.isclose(parts['objective'], history[-1], atol=1e-08, rtol=1e-08):
        raise AssertionError('Final objective does not match iteration history')
    return {
        'labels': labels,
        'weights': weights,
        'F': F,
        'objective_history': np.asarray(history),
        **parts,
        'neighbor_search_seconds': float(neighbor_search_seconds),
        'neighbor_refreshes': int(neighbor_refreshes),
        'accepted_backtracks': int(accepted_backtracks),
    }
