import math
import numpy as np
import warnings
from .config import (
    MOVE_TOL,
)
from .acceleration import NUMBA_AVAILABLE, njit


@njit(cache=True, fastmath=False)
def _moved_block_sum_matrix_numba(S, r, kii, source, target):
    c = S.shape[0]
    S_new = S.copy()
    a = source
    b = target
    S_new[a, a] = S[a, a] - 2.0 * r[a] + kii
    S_new[b, b] = S[b, b] + 2.0 * r[b] + kii
    ab = S[a, b] - r[b] + r[a] - kii
    S_new[a, b] = ab
    S_new[b, a] = ab
    for k in range(c):
        if k == a or k == b:
            continue
        val_a = S[a, k] - r[k]
        val_b = S[b, k] + r[k]
        S_new[a, k] = val_a
        S_new[k, a] = val_a
        S_new[b, k] = val_b
        S_new[k, b] = val_b
    return S_new


@njit(cache=True, fastmath=False)
def _within_from_S_numba(S, cluster_sizes, trace_K):
    trace_PK = 0.0
    for k in range(cluster_sizes.shape[0]):
        trace_PK += S[k, k] / cluster_sizes[k]
    within = trace_K - trace_PK
    if within < 0.0 and within > -1e-08:
        within = 0.0
    return within


@njit(cache=True, fastmath=False)
def _logdet_from_S_numba(S, cluster_sizes, tau):
    c = S.shape[0]
    n_total = 0.0
    for k in range(c):
        n_total += cluster_sizes[k]
    inv_sqrt = np.empty(c, dtype=np.float64)
    s = np.empty(c, dtype=np.float64)
    for k in range(c):
        inv_sqrt[k] = 1.0 / math.sqrt(cluster_sizes[k])
        s[k] = math.sqrt(cluster_sizes[k] / n_total)
    C = np.empty((c, c), dtype=np.float64)
    for i in range(c):
        for j in range(c):
            C[i, j] = S[i, j] * inv_sqrt[i] * inv_sqrt[j]
    Cs = np.zeros(c, dtype=np.float64)
    stC = np.zeros(c, dtype=np.float64)
    for i in range(c):
        for j in range(c):
            Cs[i] += C[i, j] * s[j]
            stC[j] += s[i] * C[i, j]
    stCs = 0.0
    for i in range(c):
        stCs += s[i] * Cs[i]
    M = np.empty((c, c), dtype=np.float64)
    for i in range(c):
        for j in range(c):
            Bij = C[i, j] - s[i] * stC[j] - Cs[i] * s[j] + s[i] * stCs * s[j]
            M[i, j] = tau * Bij
        M[i, i] += 1.0
    L = np.zeros((c, c), dtype=np.float64)
    logdet = 0.0
    for i in range(c):
        for j in range(i + 1):
            value = M[i, j]
            for k in range(j):
                value -= L[i, k] * L[j, k]
            if i == j:
                if value <= 0.0:
                    return -1e+300
                diag = math.sqrt(value)
                L[i, j] = diag
                logdet += 2.0 * math.log(diag)
            else:
                L[i, j] = value / L[j, j]
    return logdet


def construct_contrast_matrix_from_S(S, cluster_sizes):
    cluster_sizes = np.asarray(cluster_sizes, dtype=np.float64)
    c = len(cluster_sizes)
    n = float(np.sum(cluster_sizes))
    inv_sqrt_nk = 1.0 / np.sqrt(cluster_sizes)
    C = S * inv_sqrt_nk[:, None] * inv_sqrt_nk[None, :]
    s = np.sqrt(cluster_sizes / n)
    Hc = np.eye(c) - np.outer(s, s)
    B = Hc @ C @ Hc
    return 0.5 * (B + B.T)


def logdet_psd(B, tau):
    B_sym = 0.5 * (B + B.T)
    c = B_sym.shape[0]
    M = (tau * B_sym).copy()
    M.flat[::c + 1] += 1.0
    try:
        L = np.linalg.cholesky(M)
        return float(2.0 * np.sum(np.log(np.diag(L))))
    except np.linalg.LinAlgError:
        (sign, ld) = np.linalg.slogdet(M)
        if sign > 0 and np.isfinite(ld):
            return float(ld)
        eigvals = np.linalg.eigvalsh(B_sym)
        if np.min(eigvals) < -1e-06:
            warnings.warn(f'B has a noticeably negative eigenvalue: {np.min(eigvals):.3e}')
        eigvals = np.maximum(eigvals, 0.0)
        return float(np.sum(np.log1p(tau * eigvals)))


def within_from_S(S, cluster_sizes, trace_K):
    cluster_sizes = np.asarray(cluster_sizes, dtype=np.float64)
    trace_PK = np.sum(np.diag(S) / cluster_sizes)
    within = float(trace_K - trace_PK)
    if within < 0 and within > -1e-08:
        within = 0.0
    return within


def partition_objective_dual(S_within, S_between, cluster_sizes, trace_K_within, gamma, tau):
    within = within_from_S(S_within, cluster_sizes, trace_K_within)
    if gamma == 0.0:
        ld = 0.0
        obj = within
        return (obj, within, ld)
    B = construct_contrast_matrix_from_S(S_between, cluster_sizes)
    ld = logdet_psd(B, tau)
    obj = within - gamma * ld
    return (float(obj), float(within), float(ld))


def moved_block_sum_matrix(S, r, kii, source, target):
    c = S.shape[0]
    S_new = S.copy()
    a = source
    b = target
    S_new[a, a] = S[a, a] - 2.0 * r[a] + kii
    S_new[b, b] = S[b, b] + 2.0 * r[b] + kii
    ab = S[a, b] - r[b] + r[a] - kii
    S_new[a, b] = ab
    S_new[b, a] = ab
    for k in range(c):
        if k == a or k == b:
            continue
        val_a = S[a, k] - r[k]
        val_b = S[b, k] + r[k]
        S_new[a, k] = val_a
        S_new[k, a] = val_a
        S_new[b, k] = val_b
        S_new[k, b] = val_b
    return S_new


def normalized_indicator(labels, c):
    n = labels.size
    sizes = np.bincount(labels, minlength=c)
    if np.any(sizes == 0):
        raise ValueError('Empty cluster is not allowed')
    Q = np.zeros((n, c), dtype=np.float64)
    Q[np.arange(n), labels] = 1.0 / np.sqrt(sizes[labels])
    return Q


def optimize_F(K_w, Q):
    (A, _, Bt) = np.linalg.svd(K_w @ Q, full_matrices=False)
    return A @ Bt


def alignment_value(K_w, Q, F):
    return float(np.einsum('ij,ij->', F, K_w @ Q))


def alignment_cluster_sums(G, labels, c):
    return np.bincount(labels, weights=G[np.arange(labels.size), labels], minlength=c).astype(np.float64)


@njit(cache=False, fastmath=False)
def _factor_cluster_sums_packed_numba(data, labels, c):
    (n, total_rank) = data.shape
    out = np.zeros((c, total_rank), dtype=np.float64)
    for i in range(n):
        a = labels[i]
        for r in range(total_rank):
            out[a, r] += data[i, r]
    return out


@njit(cache=False, fastmath=False)
def _weighted_block_from_packed_sums_numba(cluster_sums, offsets, coeff):
    (c, total_rank) = cluster_sums.shape
    p = offsets.shape[0] - 1
    S = np.zeros((c, c), dtype=np.float64)
    for a in range(c):
        for b in range(a, c):
            value = 0.0
            for l in range(p):
                cl = coeff[l]
                if cl == 0.0:
                    continue
                s = offsets[l]
                e = offsets[l + 1]
                dot = 0.0
                for r in range(s, e):
                    dot += cluster_sums[a, r] * cluster_sums[b, r]
                value += cl * dot
            S[a, b] = value
            S[b, a] = value
    return S


@njit(cache=False, fastmath=False)
def _label_sweep_nystrom_packed_numba(
    data, offsets, coeff_within, coeff_between, labels, cluster_sizes, cluster_sums,
    S_within, S_between, trace_K_within, gamma, tau, rho, order, move_tol,
    use_logdet, use_align, align_G, align_sums, current_obj, current_within,
    current_ld, current_align,
):
    (n, total_rank) = data.shape
    p = offsets.shape[0] - 1
    c = cluster_sizes.shape[0]
    accepted = 0
    for pos in range(n):
        i = order[pos]
        a = labels[i]
        if cluster_sizes[a] <= 1:
            continue
        r_within = np.zeros(c, dtype=np.float64)
        r_between = np.zeros(c, dtype=np.float64)
        kii_within = 0.0
        kii_between = 0.0
        for l in range(p):
            cw = coeff_within[l]
            cb = coeff_between[l] if use_logdet else 0.0
            if cw == 0.0 and cb == 0.0:
                continue
            s = offsets[l]
            e = offsets[l + 1]
            norm2 = 0.0
            for rr in range(s, e):
                gi = data[i, rr]
                norm2 += gi * gi
                if gi != 0.0:
                    for k in range(c):
                        t = gi * cluster_sums[k, rr]
                        if cw != 0.0:
                            r_within[k] += cw * t
                        if cb != 0.0:
                            r_between[k] += cb * t
            if cw != 0.0:
                kii_within += cw * norm2
            if cb != 0.0:
                kii_between += cb * norm2
        best_obj = current_obj
        best_target = a
        best_S_within = S_within
        best_S_between = S_between
        best_sizes = cluster_sizes
        best_within = current_within
        best_ld = current_ld
        best_align = current_align
        for b in range(c):
            if b == a:
                continue
            sizes_new = cluster_sizes.copy()
            sizes_new[a] -= 1
            sizes_new[b] += 1
            S_within_new = _moved_block_sum_matrix_numba(S_within, r_within, kii_within, a, b)
            within_new = _within_from_S_numba(S_within_new, sizes_new, trace_K_within)
            if use_logdet:
                S_between_new = _moved_block_sum_matrix_numba(S_between, r_between, kii_between, a, b)
                ld_new = _logdet_from_S_numba(S_between_new, sizes_new, tau)
            else:
                S_between_new = S_between
                ld_new = 0.0
            if use_align:
                old_pair = align_sums[a] / math.sqrt(cluster_sizes[a]) + align_sums[b] / math.sqrt(cluster_sizes[b])
                new_pair = (align_sums[a] - align_G[i, a]) / math.sqrt(sizes_new[a]) + (align_sums[b] + align_G[i, b]) / math.sqrt(sizes_new[b])
                align_new = current_align + new_pair - old_pair
            else:
                align_new = 0.0
            obj_new = within_new - gamma * ld_new - rho * align_new
            if obj_new < best_obj - move_tol:
                best_obj = obj_new
                best_target = b
                best_S_within = S_within_new
                best_S_between = S_between_new
                best_sizes = sizes_new
                best_within = within_new
                best_ld = ld_new
                best_align = align_new
        if best_target != a:
            b = best_target
            for rr in range(total_rank):
                gi = data[i, rr]
                cluster_sums[a, rr] -= gi
                cluster_sums[b, rr] += gi
            if use_align:
                align_sums[a] -= align_G[i, a]
                align_sums[b] += align_G[i, b]
            labels[i] = b
            cluster_sizes = best_sizes
            S_within = best_S_within
            if use_logdet:
                S_between = best_S_between
            current_obj = best_obj
            current_within = best_within
            current_ld = best_ld
            current_align = best_align
            accepted += 1
    return (labels, cluster_sizes, cluster_sums, S_within, S_between, align_sums, current_obj, current_within, current_ld, current_align, accepted)


def _factor_cluster_sums(factors, labels, c):
    labels = np.asarray(labels, dtype=np.int64)
    data = factors.data
    if NUMBA_AVAILABLE:
        return _factor_cluster_sums_packed_numba(data, labels, c)
    out = np.zeros((c, factors.total_rank), dtype=np.float64)
    for k in range(c):
        idx = np.flatnonzero(labels == k)
        if idx.size == 0:
            raise RuntimeError(f'Empty cluster detected: {k}')
        out[k] = np.sum(data[idx], axis=0, dtype=np.float64)
    return out


def _weighted_block_from_factor_sums(factors, cluster_sums, coeff):
    coeff = np.asarray(coeff, dtype=np.float64)
    if NUMBA_AVAILABLE:
        return _weighted_block_from_packed_sums_numba(cluster_sums, factors.offsets, coeff)
    c = cluster_sums.shape[0]
    S = np.zeros((c, c), dtype=np.float64)
    for l in range(factors.p):
        cl = coeff[l]
        if cl == 0.0:
            continue
        s = int(factors.offsets[l])
        e = int(factors.offsets[l + 1])
        Gsum = cluster_sums[:, s:e]
        S += cl * (Gsum @ Gsum.T)
    return S


def optimize_labels_exact_nystrom(params, factors, feature_traces, weights, labels, c, F, rng, max_sweeps, K_align):
    gamma = params.scale * params.gamma
    tau = params.tau
    rho = params.scale * params.rho
    labels = np.asarray(labels, dtype=np.int64).copy()
    weights = np.asarray(weights, dtype=np.float64)
    n = labels.size
    sizes = np.bincount(labels, minlength=c).astype(np.int64)
    if np.any(sizes == 0):
        raise ValueError('Initialization contains an empty cluster')
    use_logdet = gamma != 0.0
    use_align = rho != 0.0
    if use_align and K_align is None:
        raise ValueError('K_align is required when rho>0')
    if use_align and (F is None or F.shape != (n, c)):
        raise ValueError('F must have shape (n,c) when rho>0')
    coeff_within = params.scale * weights ** params.beta
    coeff_between = weights.copy()
    cluster_sums = _factor_cluster_sums(factors, labels, c)
    Sw = _weighted_block_from_factor_sums(factors, cluster_sums, coeff_within)
    trace_w = float(np.dot(coeff_within, feature_traces))
    if use_logdet:
        Sb = _weighted_block_from_factor_sums(factors, cluster_sums, coeff_between)
    else:
        Sb = np.zeros((c, c), dtype=np.float64)
    if use_align:
        align_G = np.asarray(K_align @ F, dtype=np.float64)
        align_sums = alignment_cluster_sums(align_G, labels, c)
        align = float(np.sum(align_sums / np.sqrt(sizes)))
    else:
        align_G = np.zeros((n, c), dtype=np.float64)
        align_sums = np.zeros(c, dtype=np.float64)
        align = 0.0
    (obj, within, ld) = partition_objective_dual(Sw, Sb if use_logdet else None, sizes, trace_w, gamma, tau)
    obj -= rho * align
    total_moves = 0
    for sweep in range(max_sweeps):
        order = rng.permutation(n).astype(np.int64)
        if NUMBA_AVAILABLE:
            labels, sizes, cluster_sums, Sw, Sb, align_sums, obj, within, ld, align, accepted = (
                _label_sweep_nystrom_packed_numba(
                    factors.data, factors.offsets, np.asarray(coeff_within, dtype=np.float64),
                    np.asarray(coeff_between, dtype=np.float64), labels, sizes, cluster_sums,
                    Sw, Sb, trace_w, float(gamma), float(tau), float(rho), order, float(MOVE_TOL),
                    bool(use_logdet), bool(use_align), align_G, align_sums,
                    float(obj), float(within), float(ld), float(align),
                )
            )
        else:
            accepted = 0
            for i in order:
                a = int(labels[i])
                if sizes[a] <= 1:
                    continue
                gi_all = np.asarray(factors.data[i], dtype=np.float64)
                r_w = np.zeros(c, dtype=np.float64)
                r_b = np.zeros(c, dtype=np.float64)
                kii_w = 0.0
                kii_b = 0.0
                for l in range(factors.p):
                    s_l = int(factors.offsets[l])
                    e_l = int(factors.offsets[l + 1])
                    gi_l = gi_all[s_l:e_l]
                    cs_l = cluster_sums[:, s_l:e_l]
                    cw = coeff_within[l]
                    if cw != 0.0:
                        r_w += cw * (cs_l @ gi_l)
                        kii_w += cw * float(np.dot(gi_l, gi_l))
                    if use_logdet:
                        cb = coeff_between[l]
                        if cb != 0.0:
                            r_b += cb * (cs_l @ gi_l)
                            kii_b += cb * float(np.dot(gi_l, gi_l))
                best = None
                best_obj = obj
                for b in range(c):
                    if b == a:
                        continue
                    sizes_new = sizes.copy()
                    sizes_new[a] -= 1
                    sizes_new[b] += 1
                    Sw_new = moved_block_sum_matrix(Sw, r_w, kii_w, a, b)
                    if use_logdet:
                        Sb_new = moved_block_sum_matrix(Sb, r_b, kii_b, a, b)
                    else:
                        Sb_new = Sb
                    (obj_base, within_new, ld_new) = partition_objective_dual(Sw_new, Sb_new if use_logdet else None, sizes_new, trace_w, gamma, tau)
                    if use_align:
                        old_pair = align_sums[a] / np.sqrt(sizes[a]) + align_sums[b] / np.sqrt(sizes[b])
                        new_pair = (align_sums[a] - align_G[i, a]) / np.sqrt(sizes_new[a]) + (align_sums[b] + align_G[i, b]) / np.sqrt(sizes_new[b])
                        align_new = align + new_pair - old_pair
                    else:
                        align_new = 0.0
                    candidate = obj_base - rho * align_new
                    if candidate < best_obj - MOVE_TOL:
                        best_obj = candidate
                        best = (b, sizes_new, Sw_new, Sb_new, within_new, ld_new, align_new)
                if best is None:
                    continue
                (b, sizes, Sw, Sb, within, ld, align) = best
                cluster_sums[a] -= gi_all
                cluster_sums[b] += gi_all
                if use_align:
                    align_sums[a] -= align_G[i, a]
                    align_sums[b] += align_G[i, b]
                labels[i] = b
                obj = best_obj
                accepted += 1
        total_moves += int(accepted)
        if use_align:
            direct_align = float(np.sum(alignment_cluster_sums(align_G, labels, c) / np.sqrt(sizes)))
            if not np.isclose(align, direct_align, rtol=2e-09, atol=2e-09):
                raise AssertionError('Incremental alignment cache disagrees')
            align = direct_align
            obj = within - gamma * ld - rho * align
        if accepted == 0:
            break
    return (labels, float(obj), float(within), float(ld), float(align), total_moves, cluster_sums)


def compute_feature_statistics_nystrom(factors, feature_traces, labels, c, cluster_sums=None):
    p = factors.p
    cluster_sizes = np.bincount(labels, minlength=c).astype(np.float64)
    if np.any(cluster_sizes <= 0):
        raise RuntimeError('Empty cluster in compute_feature_statistics_nystrom.')
    if cluster_sums is None:
        cluster_sums = _factor_cluster_sums(factors, labels, c)
    D = np.zeros(p, dtype=np.float64)
    B_all = np.zeros((p, c, c), dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(cluster_sizes)
    svec = np.sqrt(cluster_sizes / np.sum(cluster_sizes))
    Hc = np.eye(c) - np.outer(svec, svec)
    for l in range(p):
        s_l = int(factors.offsets[l])
        e_l = int(factors.offsets[l + 1])
        Gsum = cluster_sums[:, s_l:e_l]
        S = Gsum @ Gsum.T
        D[l] = float(feature_traces[l] - np.sum(np.diag(S) / cluster_sizes))
        if D[l] < 0.0 and D[l] > -1e-08:
            D[l] = 0.0
        C_l = S * inv_sqrt[:, None] * inv_sqrt[None, :]
        B_l = Hc @ C_l @ Hc
        B_all[l] = 0.5 * (B_l + B_l.T)
    return D, B_all
