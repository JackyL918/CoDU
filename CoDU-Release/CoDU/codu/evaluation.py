from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
import math
import numpy as np
import time
from .config import (
    FEATURE_SELECTION_BUDGET_MULTIPLIERS,
    FEATURE_SELECTION_KMEANS_MAX_ITER,
    FEATURE_SELECTION_KMEANS_N_INIT,
    FEATURE_SELECTION_KMEANS_SEEDS,
    FEATURE_SELECTION_KMEANS_TOL,
)


def clustering_accuracy(y_true, y_pred):
    cm = contingency_matrix(y_true, y_pred)
    (row_ind, col_ind) = linear_sum_assignment(-cm)
    matched = cm[row_ind, col_ind].sum()
    return float(matched / len(y_true))


def purity_score(y_true, y_pred):
    cm = contingency_matrix(y_true, y_pred)
    return float(np.sum(np.max(cm, axis=0)) / len(y_true))


def evaluate_clustering(y_true, y_pred):
    return {'ACC': clustering_accuracy(y_true, y_pred), 'NMI': normalized_mutual_info_score(y_true, y_pred), 'ARI': adjusted_rand_score(y_true, y_pred), 'PUR': purity_score(y_true, y_pred)}


def run_plain_kmeans_evaluation(X_subset, y_true, c, seeds=FEATURE_SELECTION_KMEANS_SEEDS):
    X_subset = np.asarray(X_subset, dtype=np.float64)
    if X_subset.ndim != 2 or X_subset.shape[1] < 1:
        raise ValueError('KMeans evaluation needs at least one selected feature')
    seeds = tuple((int(s) for s in seeds))
    if len(seeds) == 0:
        raise ValueError('FEATURE_SELECTION_KMEANS_SEEDS must not be empty')
    start = time.time()
    per_run = []
    first_labels = None
    for km_seed in seeds:
        labels = KMeans(n_clusters=int(c), init='k-means++', n_init=int(FEATURE_SELECTION_KMEANS_N_INIT), max_iter=int(FEATURE_SELECTION_KMEANS_MAX_ITER), tol=float(FEATURE_SELECTION_KMEANS_TOL), random_state=km_seed).fit_predict(X_subset).astype(np.int64)
        if first_labels is None:
            first_labels = labels.copy()
        per_run.append(evaluate_clustering(y_true, labels))
    elapsed = time.time() - start
    metrics = {}
    for name in ('ACC', 'NMI', 'ARI', 'PUR'):
        values = np.asarray([m[name] for m in per_run], dtype=np.float64)
        metrics[name] = float(np.mean(values))
        metrics[f'{name}_STD'] = float(np.std(values, ddof=0))
    metrics['N_RUNS'] = int(len(seeds))
    return (metrics, first_labels, float(elapsed))


def _resolve_class_scaled_budgets(c, p, multipliers=FEATURE_SELECTION_BUDGET_MULTIPLIERS):
    c = int(c)
    p = int(p)
    if c < 1 or p < 1:
        raise ValueError(f'Invalid c={c}, p={p}')
    budgets = []
    seen_k = set()
    for multiplier in multipliers:
        multiplier = int(multiplier)
        if multiplier < 1:
            raise ValueError(f'Invalid feature-budget multiplier={multiplier}; must be >= 1')
        k = int(min(multiplier * c, p))
        if k not in seen_k:
            budgets.append((multiplier, k))
            seen_k.add(k)
        if k >= p:
            break
    return budgets


def evaluate_ranked_feature_subsets(X, y_true, weights, c, multipliers=FEATURE_SELECTION_BUDGET_MULTIPLIERS, kmeans_seeds=FEATURE_SELECTION_KMEANS_SEEDS):
    X = np.asarray(X, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    p = X.shape[1]
    if weights.size != p:
        raise ValueError('Feature-weight dimension mismatch in subset evaluation')
    order = np.argsort(-weights, kind='stable')
    budgets = _resolve_class_scaled_budgets(c, p, multipliers)
    results = {}
    for (multiplier, k) in budgets:
        selected = np.ascontiguousarray(order[:k], dtype=np.int64)
        (metrics, labels, elapsed) = run_plain_kmeans_evaluation(X[:, selected], y_true, c, seeds=kmeans_seeds)
        results[int(multiplier)] = {'k': int(k), 'indices': selected, 'labels': labels, 'runtime': float(elapsed), **metrics}
    return results


def _feature_budget_tag(multiplier):
    return f'{int(multiplier)}C'


def select_best_feature_selection(grid_results):
    if not grid_results:
        return None
    scores = ('FS_MEAN_ACC', 'FS_MEAN_NMI', 'FS_MEAN_PUR')
    eligible = [row for row in grid_results if all((key in row and math.isfinite(row[key]) for key in scores))]
    return max(eligible, key=lambda row: tuple((row[key] for key in scores)), default=None)
