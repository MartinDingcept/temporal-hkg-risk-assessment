"""Build, train and evaluate the packaged example on the synthetic data."""

import argparse
import os
import subprocess
import sys

from project_paths import PROJECT_ROOT, RESULTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--d-model', type=int, default=24)
    args = parser.parse_args()
    if args.epochs < 1 or args.d_model < 1:
        parser.error('--epochs and --d-model must be positive')

    env = os.environ.copy()
    env['PYTHONUTF8'] = '1'
    env.setdefault('OMP_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    env['PYTHONUNBUFFERED'] = '1'

    def run(module, *params, log=None):
        command = [sys.executable, '-m', module, *params]
        print(' '.join(command[1:]), flush=True)
        if log is None:
            subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
            return
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w', encoding='utf-8') as file:
            subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True, stdout=file, stderr=subprocess.STDOUT)
        public_log = log.read_text(encoding='utf-8').replace(f'{PROJECT_ROOT}{os.sep}', '')
        log.write_text(public_log, encoding='utf-8')

    run('data_preparation.build_full_dataset')
    run('data_preparation.build_demo_hypergraph', '--max-waybills', '800', '--max-risk-waybills', '100')
    run('data_preparation.export_link_tables')
    for task in ('person', 'outlet', 'link'):
        run(f'training.run_{task}_risk_formal', '--epochs', str(args.epochs), '--d_model', str(args.d_model),
            '--device', 'cpu', log=RESULTS_DIR / task / 'training.log')
    for version, module in (('demo_v1', 'run_graph_demo'), ('demo_v2', 'run_graph_weak_demo')):
        run(f'training.{module}', '--epochs', str(args.epochs), '--d-model', str(args.d_model),
            '--device', 'cpu', log=RESULTS_DIR / version / 'training.log')
    run('tests.evaluate')


if __name__ == '__main__':
    main()
