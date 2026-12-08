import math
import numpy as np
from .config import (
    KERNEL_EPS,
    NYSTROM_ANCHOR_COUNT,
    NYSTROM_MAX_RAM_GB,
    NYSTROM_RCOND,
    NYSTROM_SEED,
    NYSTROM_STORAGE_DTYPE,
    RBF_PAIR_SAMPLES,
    RBF_SIGMA_SCALE,
)


def estimate_rbf_sigma(x, rng):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    n = len(x)
    m = min(RBF_PAIR_SAMPLES, max(1000, 10 * n))
    idx1 = rng.integers(0, n, size=m)
    idx2 = rng.integers(0, n, size=m)
    dist = np.abs(x[idx1] - x[idx2])
    dist = dist[dist > 1e-12]
    if len(dist) == 0:
        sigma = float(np.std(x))
    else:
        sigma = float(np.median(dist))
    sigma *= RBF_SIGMA_SCALE
    if not np.isfinite(sigma) or sigma <= 1e-12:
        sigma = 1.0
    return sigma


def _nystrom_kernel_scale_from_factor(G):
    centered = G - np.mean(G, axis=0, keepdims=True)
    return float(np.einsum('ij,ij->', centered, centered, dtype=np.float64))


class PackedNystromFactors:
    def __init__(self, data, offsets):
        self.data = data
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.p = self.offsets.size - 1
        self.total_rank = data.shape[1]


def _nystrom_rbf_basis_from_anchors(anchors, sigma):
    anchors = np.asarray(anchors, dtype=np.float64).reshape(-1)
    inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
    W = np.exp(-(anchors[:, None] - anchors[None, :]) ** 2 * inv_two_sigma2)
    W = 0.5 * (W + W.T)
    (evals, evecs) = np.linalg.eigh(W)
    max_eval = float(np.max(evals)) if evals.size else 0.0
    cutoff = max(KERNEL_EPS, NYSTROM_RCOND * max(max_eval, 1.0))
    keep = evals > cutoff
    if not np.any(keep):
        return (np.zeros((anchors.size, 0), dtype=np.float64), 0)
    basis = evecs[:, keep] / np.sqrt(evals[keep])[None, :]
    return (np.asarray(basis, dtype=np.float64), int(np.sum(keep)))


def _allocate_packed_nystrom_storage(n, total_rank, output_dir):
    dtype = np.dtype(NYSTROM_STORAGE_DTYPE)
    shape = (n, total_rank)
    size_gib = n * total_rank * dtype.itemsize / 1024.0 ** 3
    if size_gib <= NYSTROM_MAX_RAM_GB:
        return np.empty(shape, dtype=dtype)
    storage_path = output_dir / 'nystrom_packed.dat'
    return np.memmap(storage_path, mode='w+', dtype=dtype, shape=shape)


def build_feature_nystrom_factors(X, output_dir, seed=123456):
    X = np.asarray(X, dtype=np.float64)
    (n, p) = X.shape
    m = min(n, int(NYSTROM_ANCHOR_COUNT))
    if m < 1:
        raise ValueError('NYSTROM_ANCHOR_COUNT must be positive')
    anchor_indices = np.random.default_rng(NYSTROM_SEED).choice(n, size=m, replace=False)
    A = X[anchor_indices]
    feature_traces = np.zeros(p, dtype=np.float64)
    active = np.ones(p, dtype=bool)
    sigmas = np.full(p, np.nan, dtype=np.float64)
    ranks = np.zeros(p, dtype=np.int64)
    bases = [None] * p
    rng = np.random.default_rng(seed)
    for l in range(p):
        x = X[:, l]
        sigma = estimate_rbf_sigma(x, rng)
        sigmas[l] = sigma
        (basis, rank_l) = _nystrom_rbf_basis_from_anchors(A[:, l], sigma)
        bases[l] = basis
        ranks[l] = rank_l
    offsets = np.zeros(p + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(ranks, dtype=np.int64)
    total_rank = int(offsets[-1])
    if total_rank <= 0:
        raise RuntimeError('All Nyström feature kernels have zero numerical rank.')
    data = _allocate_packed_nystrom_storage(n, total_rank, output_dir)
    for l in range(p):
        s = int(offsets[l])
        e = int(offsets[l + 1])
        x = X[:, l]
        if ranks[l] == 0:
            active[l] = False
            continue
        sigma = sigmas[l]
        basis = bases[l]
        inv_two_sigma2 = 1.0 / (2.0 * sigma * sigma)
        Cmat = np.exp(-(x[:, None] - A[:, l][None, :]) ** 2 * inv_two_sigma2)
        G_raw = Cmat @ basis
        scale = _nystrom_kernel_scale_from_factor(G_raw)
        if not np.isfinite(scale) or abs(scale) <= KERNEL_EPS:
            active[l] = False
            data[:, s:e] = 0
            feature_traces[l] = 0.0
            continue
        G_store = np.asarray(G_raw / math.sqrt(scale), dtype=NYSTROM_STORAGE_DTYPE)
        data[:, s:e] = G_store
        G_double = np.asarray(G_store, dtype=np.float64)
        feature_traces[l] = float(np.einsum('ij,ij->', G_double, G_double, dtype=np.float64))
    if not np.any(active):
        raise RuntimeError('All Nyström feature kernels are degenerate.')
    if isinstance(data, np.memmap):
        data.flush()
    return PackedNystromFactors(data, offsets), feature_traces, active, sigmas
