"""Run the complete reproduction pipeline; optionally provide the original RDA locally."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rda', type=Path)
    args = parser.parse_args()
    commands = [['download_data.py'] + (['--rda', str(args.rda.resolve())] if args.rda else []), ['numerical_validation.py'], ['continuous_bounds.py'], ['clinical_analysis.py'], ['monte_carlo.py'], ['figures.py'], ['check_results.py']]
    logs = ROOT / 'results' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    for command in commands:
        print(command[0], flush=True)
        log = logs / (Path(command[0]).stem + '.txt')
        with log.open('w', encoding='utf-8') as file:
            completed = subprocess.run([sys.executable, *command], cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT)
        if completed.returncode:
            print(log.read_text(encoding='utf-8'), file=sys.stderr)
            raise SystemExit(completed.returncode)
    print('Reproduction completed. Outputs: results/', flush=True)


if __name__ == "__main__":
    main()
