import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import uuid4

from .experiment import run_grid
from .results import lock_run


ROOT = Path(__file__).resolve().parents[1]


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='backslashreplace')

    parser = argparse.ArgumentParser(description='Run a CoDU feature-selection experiment.')
    parser.add_argument('--data', type=Path, help='MATLAB dataset (default: Datasets/Jaffe.mat)')
    parser.add_argument('--output-dir', type=Path, help='Root directory for new runs')
    parser.add_argument('--resume', type=Path, help='Directory of a run to resume')
    args = parser.parse_args()

    try:
        if args.resume is not None:
            if args.output_dir is not None:
                parser.error('--output-dir applies only to new runs')
            output_dir = args.resume.expanduser().resolve(strict=True)
            with lock_run(output_dir):
                manifest = json.loads((output_dir / 'run_manifest.json').read_text(encoding='utf-8'))
                data = args.data or Path(manifest['dataset']['path'])
                run_grid(data.expanduser().resolve(strict=True), output_dir, manifest)
            return

        data_path = (args.data or ROOT / 'Datasets' / 'Jaffe.mat').expanduser().resolve(strict=True)
        if not data_path.is_file():
            raise ValueError(f'Expected a dataset file: {data_path}')
        root = (args.output_dir or ROOT / 'results_dklw').expanduser().resolve()
        run_id = f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
        output_dir = root / data_path.stem / run_id
        output_dir.mkdir(parents=True, exist_ok=False)
        with lock_run(output_dir):
            run_grid(data_path, output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
