"""Run the full final protocol inside a Colab GPU runtime."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--fresh', action='store_true', help='Regenerate every case from the packaged cohort.')
parser.add_argument('--inputs', type=Path, default=Path('/content/milestone3_inputs.zip'))
parser.add_argument('--pilot', type=Path, default=Path('/content/milestone3_results_9e7780172a85.zip'))
args = parser.parse_args()
if not Path('/content').is_dir():
    parser.error('Run this entry point in a Colab GPU runtime.')
if not args.fresh:
    from shutil import copyfile
    root = Path('/content/milestone3_expanded')
    root.mkdir(exist_ok=True)
    for source, name in ((args.inputs, 'milestone3_inputs.zip'),
                         (args.pilot, 'milestone3_results_9e7780172a85.zip')):
        if not source.is_file():
            parser.error(f'Missing {source}. Supply the archive or use --fresh.')
        target = root / name
        if source.resolve() != target.resolve():
            copyfile(source, target)
    with ZipFile(root / 'milestone3_results_9e7780172a85.zip') as archive:
        (root / 'experiment_config.json').write_bytes(archive.read('experiment_config.json'))

env = dict(os.environ, MILESTONE4_FRESH='1' if args.fresh else '0', HF_HUB_DISABLE_XET='1',
           OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
code = Path(__file__).resolve().parent
for name in ('fetch_references.py', 'generate_expanded.py', 'evaluate_expanded.py', 'plot_expanded.py'):
    subprocess.run([sys.executable, '-u', str(code / name)], env=env, check=True)
