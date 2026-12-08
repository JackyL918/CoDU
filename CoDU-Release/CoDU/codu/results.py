from contextlib import contextmanager
from copy import copy
from datetime import datetime
from datetime import timezone
from pathlib import Path
import hashlib
import json
import numpy as np
import os
import pandas as pd
from .config import (
    BEST_FS_EXCEL_SUFFIX,
    FEATURE_SELECTION_BUDGET_MULTIPLIERS,
    OUTPUT_CSV,
)
from .evaluation import (
    _feature_budget_tag,
    select_best_feature_selection,
)


def save_best_feature_selection_excel(best, output_dir):
    if best is None:
        return None
    budget_columns = [f'{m}c' for m in FEATURE_SELECTION_BUDGET_MULTIPLIERS]
    acc_row = {'Metric': 'ACC'}
    nmi_row = {'Metric': 'NMI'}
    pur_row = {'Metric': 'PUR'}
    for multiplier in FEATURE_SELECTION_BUDGET_MULTIPLIERS:
        tag = _feature_budget_tag(multiplier)
        col_name = f'{int(multiplier)}c'
        acc_row[col_name] = best.get(f'FS{tag}_ACC', np.nan)
        nmi_row[col_name] = best.get(f'FS{tag}_NMI', np.nan)
        pur_row[col_name] = np.nan
    acc_row['Mean'] = float(best['FS_MEAN_ACC'])
    nmi_row['Mean'] = float(best['FS_MEAN_NMI'])
    pur_row['Mean'] = float(best['FS_MEAN_PUR'])
    best_table = pd.DataFrame([acc_row, nmi_row, pur_row], columns=['Metric', *budget_columns, 'Mean'])
    dataset_name = best['dataset']
    excel_name = f'{dataset_name}{BEST_FS_EXCEL_SUFFIX}'
    excel_path = os.path.join(output_dir, excel_name)
    tmp_path = excel_path + '.tmp.xlsx'
    params = ('dataset', 'n', 'd', 'c', 'config_id', 'beta', 'lambda_gamma', 'tau', 'lambda_rho', 'gamma', 'rho', 'seed', 'anchor_count', 'anchor_link_count', 'runtime')
    try:
        with pd.ExcelWriter(tmp_path, engine='openpyxl') as writer:
            best_table.to_excel(writer, index=False, sheet_name='Best', float_format='%.6f')
            pd.DataFrame([{'Field': key, 'Value': best[key]} for key in params]).to_excel(writer, index=False, sheet_name='Configuration')
            configuration = writer.book['Configuration']
            configuration.freeze_panes = 'A2'
            configuration.column_dimensions['A'].width = 24
            configuration.column_dimensions['B'].width = 35
            ws = writer.book['Best']
            ws.freeze_panes = 'B2'
            ws.column_dimensions['A'].width = 12
            for col_idx in range(2, len(budget_columns) + 3):
                col_letter = ws.cell(row=1, column=col_idx).column_letter
                ws.column_dimensions[col_letter].width = 12
            for cell in ws[1]:
                font = copy(cell.font)
                font.bold = True
                cell.font = font
            for row_cells in ws.iter_rows(min_row=2, max_row=4, min_col=2, max_col=len(budget_columns) + 2):
                for cell in row_cells:
                    cell.number_format = '0.000000'
        os.replace(tmp_path, excel_path)
    except PermissionError:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        return None
    return excel_path


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda : stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def utc_timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


@contextmanager
def lock_run(output_dir):
    with (output_dir / 'run.lock').open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError(f'Another process is already using {output_dir}') from exc
        yield


def json_default(value):
    if isinstance(value, (type, np.dtype)):
        return getattr(value, '__name__', str(value))
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def atomic_write(path, write, encoding='utf-8'):
    temp = path.with_name(path.name + '.tmp')
    try:
        with temp.open('w', encoding=encoding, newline='') as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, data):

    def serialize(handle):
        json.dump(data, handle, ensure_ascii=False, indent=2, default=json_default, allow_nan=False)
        handle.write('\n')
    atomic_write(path, serialize)


def restore_rows(path, manifest, configs):
    if not path.is_file():
        if manifest.get('completed_configs', 0):
            raise ValueError(f'The run records completed configurations but is missing {path.name}.')
        return []
    rows = pd.read_csv(path, encoding='utf-8-sig', float_precision='round_trip', converters={'dataset': str}).to_dict('records')
    keys = ('beta', 'lambda_gamma', 'tau', 'lambda_rho', 'seed')
    seen = set()
    for row in rows:
        config_id = int(row['config_id'])
        if (
            config_id != row['config_id'] or config_id in seen or not 1 <= config_id <= len(configs)
            or tuple(row[key] for key in keys) != configs[config_id - 1]
            or any(
                row[key] != manifest['dataset'][field]
                for key, field in (('dataset', 'name'), ('n', 'n'), ('d', 'd'), ('c', 'c'))
            )
        ):
            raise ValueError(f'Invalid or duplicate configuration ID {config_id} in {path.name}.')
        seen.add(config_id)
    if len(rows) < manifest.get('completed_configs', 0):
        raise ValueError(f'{path.name} contains fewer rows than the run manifest.')
    return sorted(rows, key=lambda row: row['config_id'])


def save_run_results(output_dir, manifest, grid_results, *, write_csv):
    if write_csv:
        df = pd.DataFrame(grid_results)
        atomic_write(output_dir / OUTPUT_CSV, lambda handle: df.to_csv(handle, index=False), encoding='utf-8-sig')
    manifest['completed_configs'] = len(grid_results)
    manifest['remaining_configs'] = manifest['planned_configs'] - len(grid_results)
    manifest['status'] = 'complete' if not manifest['remaining_configs'] else 'partial'
    manifest['updated_at_utc'] = utc_timestamp()
    best = select_best_feature_selection(grid_results)
    if best is not None:
        keys = (
            'dataset', 'n', 'd', 'c', 'config_id', 'beta', 'lambda_gamma', 'gamma', 'tau',
            'lambda_rho', 'rho', 'seed', 'anchor_count', 'anchor_link_count', 'runtime',
            'feature_selection_eval_runtime', 'FS_MEAN_ACC', 'FS_MEAN_NMI', 'FS_MEAN_ARI', 'FS_MEAN_PUR',
        )
        report = {key: best[key] for key in keys}
        report['run_id'] = manifest['run_id']
        report['status'] = manifest['status']
        report['completed_configs'] = manifest['completed_configs']
        report['planned_configs'] = manifest['planned_configs']
        report['source_csv'] = OUTPUT_CSV
        report['selection_rule'] = 'max FS_MEAN_ACC, then FS_MEAN_NMI, then FS_MEAN_PUR'
        metrics = ('k', 'ACC', 'ACC_STD', 'NMI', 'NMI_STD', 'ARI', 'ARI_STD', 'PUR', 'PUR_STD', 'N_RUNS', 'runtime')
        report['budgets'] = [
            {'multiplier': multiplier, **{key: best[f'FS{multiplier}C_{key}'] for key in metrics}}
            for multiplier in FEATURE_SELECTION_BUDGET_MULTIPLIERS
            if f'FS{multiplier}C_k' in best
        ]
        write_json(output_dir / 'best_config.json', report)
    write_json(output_dir / 'run_manifest.json', manifest)
    return save_best_feature_selection_excel(best, output_dir)
