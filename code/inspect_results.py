"""Inspect delivered measurements for one run or an entire comparison."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prompt', help='Show all images and saved scores for a prompt ID, for example E051.')
parser.add_argument('--setting', action='append', help='Filter to one or more setting IDs.')
args = parser.parse_args()
results = Path(__file__).resolve().parents[1] / 'results'
name = 'generation_scores.csv' if args.prompt else 'model_metrics.csv'
with (results / name).open(newline='') as stream:
    rows = list(csv.DictReader(stream))
if args.setting:
    rows = [row for row in rows if row['setting'] in args.setting]
if args.prompt:
    rows = [row for row in rows if row['prompt_id'] == args.prompt.upper()]
    if not rows:
        parser.error('No measurements match the requested prompt and setting.')
    print(rows[0]['prompt'].strip().replace(' .', '.'))
    print(f'{"Setting":28} {"Seed":>6}  {"CLIP cosine":>11}  {"Source":>9}')
    for row in rows:
        score = 'filtered' if row['safety_flagged'] == 'True' else f'{float(row["clip_cosine"]):.4f}'
        print(f'{row["setting"]:28} {row["seed"]:>6}  {score:>11}  {row["source"]:>9}')
else:
    for row in rows:
        print(f'{row["setting"]:28} n={row["n_generated"]}  FID={float(row["fid"]):.2f}  '
              f'IS={float(row["inception_score"]):.2f}  CLIP={float(row["clip_cosine_mean"]):.4f}')
