from dataclasses import dataclass
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import time

import numpy as np

from . import config
from .anchors import make_anchor_context
from .data import load_dataset, preprocess_data
from .evaluation import (
    _feature_budget_tag,
    evaluate_clustering,
    evaluate_ranked_feature_subsets,
    run_plain_kmeans_evaluation,
    select_best_feature_selection,
)
from .kernels import build_feature_nystrom_factors
from .model import fit_model, initialize_labels
from .results import file_sha256, json_default, restore_rows, save_run_results, utc_timestamp


@dataclass(frozen=True)
class ModelParameters:
    beta: float
    gamma: float
    tau: float
    rho: float
    scale: float


def build_grid_configs():
    configs = []
    for beta in config.BETA_GRID:
        for seed in config.GRID_SEEDS:
            for rho in config.LAMBDA_RHO_GRID:
                configs.append((float(beta), 0.0, 1.0, float(rho), int(seed)))
                for gamma in config.LAMBDA_GAMMA_GRID:
                    for tau in config.TAU_GRID:
                        configs.append((float(beta), float(gamma), float(tau), float(rho), int(seed)))
    return configs


def run_identity(data_path, n, d, c, configs):
    package_dir = Path(__file__).resolve().parent
    source_files = sorted(package_dir.glob('*.py'))
    code = '\n'.join(f'{file.name}:{file_sha256(file)}' for file in source_files)
    packages = {}
    for package in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'numba'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    identity = {
        'dataset': {
            'name': data_path.stem, 'path': str(data_path), 'sha256': file_sha256(data_path),
            'n': n, 'd': d, 'c': c,
        },
        'implementation_sha256': hashlib.sha256(code.encode('utf-8')).hexdigest(),
        'settings': {name: value for name, value in vars(config).items() if name.isupper()},
        'grid_sha256': hashlib.sha256(json.dumps(configs).encode('utf-8')).hexdigest(),
        'planned_configs': len(configs),
        'environment': {
            'device': 'CPU',
            'processor': os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor(),
            'platform': platform.platform(), 'python': platform.python_version(), 'packages': packages,
            'threads': {name: os.environ.get(name) for name in (
                'LOKY_MAX_CPU_COUNT', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            )},
        },
    }
    return json.loads(json.dumps(identity, default=json_default, allow_nan=False))


def run_configuration(params, X, y, c, factors, traces, active, sigmas, context, initial_labels, seed):
    start = time.perf_counter()
    result = fit_model(
        params, X, factors, traces, active, c, seed, sigmas=sigmas,
        initial_labels=initial_labels, shared_align_context=context,
    )
    metrics = evaluate_clustering(y, result['labels'])
    weights = result['weights']
    positive_weights = weights[weights > 0]
    entropy = float(-np.sum(positive_weights * np.log(positive_weights)))
    summary = {
        **metrics,
        'scaled_objective': result['objective'],
        'final_F_orth_error': float(np.linalg.norm(result['F'].T @ result['F'] - np.eye(c))),
        'max_weight': float(np.max(weights)),
        'active_features': int(np.count_nonzero(weights > config.ACTIVE_WEIGHT_THRESHOLD)),
        'effective_features': float(1.0 / np.sum(weights ** 2)),
        'weight_entropy': entropy,
        'normalized_entropy': entropy / np.log(X.shape[1]) if X.shape[1] > 1 else 0.0,
    }
    for key in (
        'raw_objective', 'objective_scale', 'within', 'scaled_within', 'logdet', 'alignment',
        'rho_alignment', 'scaled_rho_alignment', 'gamma_logdet', 'scaled_gamma_logdet',
        'logdet_within_ratio', 'neighbor_search_seconds', 'neighbor_refreshes', 'accepted_backtracks',
    ):
        summary[key] = result[key]
    summary['runtime'] = time.perf_counter() - start

    start = time.perf_counter()
    selected = evaluate_ranked_feature_subsets(
        X, y, weights, c, multipliers=config.FEATURE_SELECTION_BUDGET_MULTIPLIERS,
        kmeans_seeds=config.FEATURE_SELECTION_KMEANS_SEEDS,
    )
    summary['feature_selection_eval_runtime'] = time.perf_counter() - start
    for multiplier, scores in selected.items():
        tag = _feature_budget_tag(multiplier)
        for key in ('k', 'ACC', 'ACC_STD', 'NMI', 'NMI_STD', 'ARI', 'ARI_STD', 'PUR', 'PUR_STD', 'N_RUNS', 'runtime'):
            summary[f'FS{tag}_{key}'] = scores[key]
    for metric in ('ACC', 'NMI', 'ARI', 'PUR'):
        summary[f'FS_MEAN_{metric}'] = float(np.mean([scores[metric] for scores in selected.values()]))
    return summary, weights


def run_grid(data_path, output_dir, previous_manifest=None):
    X_raw, y, labels = load_dataset(data_path)
    n, p = X_raw.shape
    c = len(labels)
    configs = build_grid_configs()
    identity = run_identity(data_path, n, p, c, configs)
    output_file = output_dir / config.OUTPUT_CSV
    if previous_manifest is None:
        manifest = {
            'schema_version': 2,
            'run_id': output_dir.name,
            'created_at_utc': utc_timestamp(),
            **identity,
            'timing_scope': {
                'runtime': 'Model fit and statistics, excluding shared preparation and subset K-means',
                'feature_selection_eval_runtime': 'K-means evaluation across all budgets',
                'FS{m}C_runtime': 'K-means evaluation for budget m*c',
            },
        }
        rows = []
    else:
        if previous_manifest.get('schema_version') != 2:
            raise ValueError('This run was created by a different experiment version. Start a new run.')
        changed = [key for key, value in identity.items() if previous_manifest.get(key) != value]
        if changed:
            raise ValueError(f"Cannot resume because these run settings changed: {', '.join(changed)}")
        manifest = previous_manifest
        rows = restore_rows(output_file, manifest, configs)

    print(f'{data_path.stem}: {n} samples, {p} features, {c} clusters | {len(rows)}/{len(configs)} complete', flush=True)
    print(f'Output: {output_dir}', flush=True)
    save_run_results(output_dir, manifest, rows, write_csv=False)
    completed = {row['config_id'] for row in rows}
    if len(rows) == len(configs):
        print_summary(rows)
        return

    X = preprocess_data(X_raw)
    baseline, _, baseline_time = run_plain_kmeans_evaluation(
        X, y, c, seeds=config.FEATURE_SELECTION_KMEANS_SEEDS,
    )
    print(f"All features: ACC={baseline['ACC']:.2%}, NMI={baseline['NMI']:.2%}", flush=True)
    factors, traces, active, sigmas = build_feature_nystrom_factors(X, output_dir)
    context = make_anchor_context(X, sigmas, active) if any(row[3] for row in configs) else None
    seeds = {row[4] for row in configs}
    initial_labels = {seed: initialize_labels(X, c, seed) for seed in seeds}
    active_count = int(np.count_nonzero(active))

    first_pending = next(index for index in range(1, len(configs) + 1) if index not in completed)
    for config_id, (beta, lambda_gamma, tau, lambda_rho, seed) in enumerate(configs, start=1):
        if config_id in completed:
            continue
        scale = float(active_count ** (beta - 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f'Invalid objective scale for configuration {config_id}: {scale}')
        params = ModelParameters(beta, lambda_gamma / scale, tau, lambda_rho / scale, scale)
        scores, weights = run_configuration(
            params, X, y, c, factors, traces, active, sigmas, context, initial_labels[seed], seed,
        )
        row = {
            'dataset': data_path.stem, 'n': n, 'd': p, 'c': c, 'config_id': config_id,
            'beta': beta, 'lambda_gamma': lambda_gamma, 'gamma': params.gamma,
            'lambda_rho': lambda_rho, 'rho': params.rho, 'tau': tau,
            'gamma_tau': params.gamma * tau, 'seed': seed,
            'anchor_count': config.ANCHOR_COUNT,
            'anchor_link_count': min(config.ANCHOR_COUNT, config.ANCHOR_LINK_COUNT),
            **scores,
            **{f'KMEANS_ALL_{key}': value for key, value in baseline.items()},
            'KMEANS_ALL_runtime': baseline_time,
            **{f'w{index}': float(value) for index, value in enumerate(weights, start=1)},
        }
        rows.append(row)
        save_run_results(output_dir, manifest, rows, write_csv=True)
        if config_id == first_pending or config_id % 10 == 0 or config_id == len(configs):
            print(
                f"[{len(rows)}/{len(configs)}] Mean ACC={row['FS_MEAN_ACC']:.2%}, "
                f"NMI={row['FS_MEAN_NMI']:.2%}, fit={row['runtime']:.1f}s",
                flush=True,
            )
    print_summary(rows)


def print_summary(rows):
    best = select_best_feature_selection(rows)
    if best is not None:
        print(
            f"Best configuration {best['config_id']}: "
            f"mean ACC={best['FS_MEAN_ACC']:.2%}, NMI={best['FS_MEAN_NMI']:.2%}",
            flush=True,
        )
