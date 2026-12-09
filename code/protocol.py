from pathlib import Path
import json
import os
import random
from zipfile import ZipFile

import pandas as pd

FRESH = os.environ.get('MILESTONE4_FRESH') == '1'
ROOT = Path('/content/milestone4_fresh' if FRESH else '/content/milestone3_expanded')
INPUTS = ROOT / 'milestone3_inputs.zip'
OUT = ROOT / 'evaluation'
DATASET = 'EliMC/flickr30k'
DATASET_REVISION = 'f2e351b368ade02063294be25cb340e9d3d81ae3'
ADDITION_SEED = 27183
BOOTSTRAP_SEED = 53419
SEEDS = [103, 1103, 2103]
STEPS = 25
RESOLUTION = 512
MODEL_PROMPTS = 100
SWEEP_PROMPTS = 75
MODELS = {'sd15': 'stable-diffusion-v1-5/stable-diffusion-v1-5', 'sd14': 'CompVis/stable-diffusion-v1-4'}
CLIP = 'openai/clip-vit-base-patch32'
REVISIONS = {'sd15': '451f4fe16113bff5a5d2269ed5ad43b0592e9a14',
             'sd14': '133a221b8aa7292a167afc5127cb63fb5005638b',
             'clip': '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'}
BASELINE = 'sd15_cfg7.5_last'
COMPARATOR = 'sd14_cfg7.5_last'
SWEEP = [
    dict(setting=f'sd15_cfg{g:g}_{layer}', model='sd15', guidance=g, embedding=layer)
    for g in (1., 7.5, 12.) for layer in ('last', 'penultimate')
]
SETTINGS = SWEEP + [dict(setting=COMPARATOR, model='sd14', guidance=7.5, embedding='last')]
SETTINGS_BY_ID = {setting['setting']: setting for setting in SETTINGS}
EXCLUDED_IDS = [1310, 2461, 1478, 2167, 1580]

def prepare_cohort():
    OUT.mkdir(parents=True, exist_ok=True)
    if FRESH:
        cohort = pd.read_csv(Path(__file__).resolve().parents[1] / 'results/evaluation_prompts.csv')
        assert len(cohort) == MODEL_PROMPTS and cohort.image_id.is_unique and cohort.prompt_id.is_unique
        assert cohort.in_sweep.sum() == SWEEP_PROMPTS
        cohort.to_csv(OUT / 'evaluation_prompts.csv', index=False)
        return cohort
    original = pd.DataFrame(json.loads((ROOT / 'experiment_config.json').read_text())['selected'])
    with ZipFile(INPUTS) as z:
        data = pd.read_csv(z.open('data/processed/captions.csv'))
    pool = (data.dropna(subset=['caption'])
            .loc[lambda d: d.caption.str.strip().ne('') & ~d.image_id.isin(EXCLUDED_IDS)]
            .sort_values(['image_id', 'caption_id']).drop_duplicates('image_id').set_index('image_id', drop=False))
    assert original.image_id.nunique() == len(original) == 50
    original = original.sort_values('prompt_id')
    assert pool.loc[original.image_id, 'caption'].tolist() == original.caption.tolist()
    remaining = sorted(set(pool.image_id) - set(original.image_id))
    new_ids = random.Random(ADDITION_SEED).sample(remaining, MODEL_PROMPTS - len(original))
    added = pool.loc[new_ids].reset_index(drop=True).copy()
    added['prompt_id'] = [f'E{i:03d}' for i in range(len(original) + 1, MODEL_PROMPTS + 1)]
    all_prompts = pd.concat([original, added], ignore_index=True)
    all_prompts['original_pilot'] = all_prompts.prompt_id.isin(original.prompt_id)
    all_prompts['in_sweep'] = all_prompts.index < SWEEP_PROMPTS
    assert all_prompts.image_id.is_unique and all_prompts.original_filename.is_unique
    assert all_prompts.in_sweep.sum() == SWEEP_PROMPTS
    all_prompts.to_csv(OUT / 'evaluation_prompts.csv', index=False)
    return all_prompts

def cases_for(setting, cohort):
    used = cohort if setting in {BASELINE, COMPARATOR} else cohort.loc[cohort.in_sweep]
    for prompt in used.itertuples(index=False):
        for seed in SEEDS:
            if FRESH or not prompt.original_pilot or seed not in (103, 1103):
                yield prompt, seed
