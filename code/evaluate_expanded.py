"""Score paired Flickr30k cases from archived and newly generated PNGs."""
import gc
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torchmetrics.image.fid import NoTrainInceptionV3
from transformers import CLIPModel, CLIPProcessor

from protocol import (
    BASELINE, BOOTSTRAP_SEED, CLIP, COMPARATOR, FRESH, OUT, REVISIONS, ROOT, SEEDS, SETTINGS,
    SETTINGS_BY_ID, SWEEP, prepare_cohort,
)

ARCHIVE = ROOT / 'milestone3_results_9e7780172a85.zip'
DEVICE = 'cuda'
METRIC_BATCH = 24
BOOTSTRAP_DRAWS = 5000
IS_SPLITS = 5
IS_SEED = 7615

class PairedInceptionFeatures(NoTrainInceptionV3):
    """Return pooled features and logits from the same TorchMetrics forward pass."""

    def forward(self, images):
        return self._torch_fidelity_forward(images)


def store_archive():
    """Use only the pilot PNGs verified against the team's SHA-256 manifest."""
    pilot = ROOT / 'pilot_images'
    pilot.mkdir(exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        settings = json.loads(archive.read('experiment_config.json'))
        assert settings == json.loads((ROOT / 'experiment_config.json').read_text())
        assert json.loads(archive.read('model_revisions.json')) == REVISIONS
        saved = pd.read_csv(archive.open('tables/generation_manifest.csv'))
        for row in saved.itertuples(index=False):
            expected = f'images/{row.run_id}.png'
            assert row.image_file == expected
            contents = archive.read(expected)
            assert sha256(contents).hexdigest() == row.image_sha256
            (pilot / f'{row.run_id}.png').write_bytes(contents)
    fields = ['setting', 'run_id', 'prompt_id', 'prompt', 'seed', 'safety_flagged',
              'initial_noise_sha256', 'image_sha256', 'model_revision']
    return saved[fields].assign(source='pilot')

def collect_runs(cohort):
    additions = pd.DataFrame(json.loads(p.read_text()) for p in sorted((ROOT / 'new_records').glob('*.json')))
    runs = additions if FRESH else pd.concat([store_archive(), additions], ignore_index=True)
    assert runs.run_id.is_unique and not runs.duplicated(['setting', 'prompt_id', 'seed']).any()
    expected = {
        (setting['setting'], row.prompt_id, seed)
        for setting in SETTINGS
        for row in cohort.itertuples(index=False)
        if row.in_sweep or setting['setting'] in {BASELINE, COMPARATOR}
        for seed in SEEDS
    }
    assert set(runs[['setting', 'prompt_id', 'seed']].itertuples(index=False, name=None)) == expected
    assert runs.prompt.eq(runs.prompt_id.map(cohort.set_index('prompt_id').caption)).all()
    assert runs.groupby('seed').initial_noise_sha256.nunique().eq(1).all()
    for row in runs.itertuples(index=False):
        model = SETTINGS_BY_ID[row.setting]['model']
        assert row.model_revision == REVISIONS[model]
        folder = 'pilot_images' if row.source == 'pilot' else 'new_images'
        path = ROOT / folder / f'{row.run_id}.png'
        assert sha256(path.read_bytes()).hexdigest() == row.image_sha256
    return runs.sort_values(['setting', 'prompt_id', 'seed']).reset_index(drop=True)

def image_path(row):
    folder = 'pilot_images' if row.source == 'pilot' else 'new_images'
    return ROOT / folder / f'{row.run_id}.png'

def open_rgb(path):
    with Image.open(path) as image:
        return image.convert('RGB')

@torch.inference_mode()
def inception_features(extractor, paths):
    features, logits = [], []
    for offset in range(0, len(paths), METRIC_BATCH):
        images = [ImageOps.pad(open_rgb(p), (256, 256), method=Image.Resampling.LANCZOS,
                              color=(0, 0, 0)) for p in paths[offset:offset + METRIC_BATCH]]
        arrays = np.stack([np.asarray(im, dtype=np.uint8) for im in images])
        tensor = torch.from_numpy(arrays).permute(0, 3, 1, 2).contiguous().to(DEVICE)
        batch_features, batch_logits = extractor(tensor)
        features.append(batch_features.cpu().numpy())
        logits.append(batch_logits.cpu().numpy())
    return np.concatenate(features), np.concatenate(logits)

@torch.inference_mode()
def measure_clip(rows):
    clip = CLIPModel.from_pretrained(CLIP, revision=REVISIONS['clip'], token=False).eval().to(DEVICE)
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISIONS['clip'], token=False)
    values = []
    for offset in range(0, len(rows), METRIC_BATCH):
        batch = rows.iloc[offset:offset + METRIC_BATCH]
        inputs = processor(text=batch.prompt.tolist(), images=[open_rgb(image_path(row)) for row in batch.itertuples()],
                           return_tensors='pt', padding=True, truncation=True).to(DEVICE)
        result = clip(**inputs)
        values.extend(torch.nn.functional.cosine_similarity(result.image_embeds, result.text_embeds).cpu().tolist())
    assert len(values) == len(rows) and np.isfinite(values).all()
    return np.array(values)

def fid_score(real, generated):
    """Compute FID using the exact sample-rank form of the covariance trace."""
    real, generated = np.asarray(real, dtype=np.float64), np.asarray(generated, dtype=np.float64)
    mean_difference = real.mean(0) - generated.mean(0)
    centered_real = (real - real.mean(0)) / np.sqrt(len(real) - 1)
    centered_generated = (generated - generated.mean(0)) / np.sqrt(len(generated) - 1)
    singular_values = np.linalg.svd(centered_real @ centered_generated.T, compute_uv=False)
    return float(max(0., np.sum(mean_difference ** 2) + np.sum(centered_real ** 2)
                     + np.sum(centered_generated ** 2) - 2 * singular_values.sum()))

def inception_score(logits):
    """Match the assignment's original TorchMetrics split protocol."""
    data = torch.as_tensor(logits)
    generator = torch.Generator('cpu').manual_seed(IS_SEED)
    data = data[torch.randperm(len(data), generator=generator)]
    splits = data.chunk(IS_SPLITS, dim=0)
    assert len(splits) == IS_SPLITS and min(len(split) for split in splits) >= 2
    split_scores = []
    for split in splits:
        prob = split.softmax(dim=1)
        log_prob = split.log_softmax(dim=1)
        split_scores.append((prob * (log_prob - prob.mean(0).log())).sum(1).mean().exp())
    scores = torch.stack(split_scores)
    return float(scores.mean()), float(scores.std())

def matched_cases(raw, scores, settings, prompt_ids, seeds):
    group = raw.loc[raw.setting.isin(settings) & raw.prompt_id.isin(prompt_ids) & raw.seed.isin(seeds)].copy()
    assert len(group) == len(settings) * len(prompt_ids) * len(seeds)
    blocked = pd.MultiIndex.from_frame(group.loc[group.safety_flagged, ['prompt_id', 'seed']].drop_duplicates())
    keys = pd.MultiIndex.from_frame(group[['prompt_id', 'seed']])
    matched = group.loc[~keys.isin(blocked)].copy()
    matched['clip_cosine'] = matched.run_id.map(scores)
    assert len(matched) == (len(prompt_ids) * len(seeds) - len(blocked)) * len(settings)
    assert matched.clip_cosine.notna().all()
    return matched, len(blocked)

def summarize_distribution(matched, raw, real, feats, logits, excluded, settings):
    retained_prompts = sorted(matched.prompt_id.unique())
    ref = np.stack([real[pid] for pid in retained_prompts])
    summary = []
    for setting in settings:
        ran = raw.loc[raw.setting.eq(setting)]
        frame = matched.loc[matched.setting.eq(setting)].sort_values(['prompt_id', 'seed'])
        feature_matrix = np.stack([feats[key] for key in frame.run_id])
        logits_matrix = np.stack([logits[key] for key in frame.run_id])
        inception, sd = inception_score(logits_matrix)
        prompt_mean = frame.groupby('prompt_id').clip_cosine.mean()
        seed_sd = frame.groupby('prompt_id').clip_cosine.std()
        summary.append(dict(SETTINGS_BY_ID[setting], n_real=len(ref), n_generated=len(frame),
                            excluded_prompt_seed_pairs=excluded, flagged_in_setting=int(ran.safety_flagged.sum()),
                            fid=fid_score(ref, feature_matrix), inception_score=inception,
                            inception_split_std=sd, clip_cosine_mean=prompt_mean.mean(),
                            mean_within_prompt_clip_sd=seed_sd.mean(), n_prompts_with_multiple_seeds=seed_sd.count()))
    return pd.DataFrame(summary)

def bootstrap_contrast(frame, a, b):
    pivot = frame.groupby(['prompt_id', 'setting']).clip_cosine.mean().unstack()
    prompt_deltas = (pivot[a] - pivot[b]).dropna().to_numpy()
    assert len(prompt_deltas) >= 2
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = rng.integers(len(prompt_deltas), size=(BOOTSTRAP_DRAWS, len(prompt_deltas)))
    low, high = np.quantile(prompt_deltas[samples].mean(axis=1), [.025, .975])
    return dict(setting_a=a, setting_b=b, n_prompts=len(prompt_deltas),
                n_matched_pairs_per_setting=len(frame.loc[frame.setting.eq(a)]),
                clip_delta_a_minus_b=prompt_deltas.mean(), ci_low=low, ci_high=high)

def run_evaluation():
    cohort = prepare_cohort()
    runs = collect_runs(cohort)
    print(f'{len(runs)} generations validated, including {int(runs.source.eq("pilot").sum())} from the pilot.',
          flush=True)
    retained = runs.loc[~runs.safety_flagged].copy()
    ref_paths = [ROOT / 'reference' / f'{pid}.jpg' for pid in cohort.prompt_id]
    audit = json.loads((ROOT / 'reference_audit.json').read_text())
    for path in ref_paths:
        assert sha256(path.read_bytes()).hexdigest() == audit['reference_sha256'][path.stem]
    extractor = PairedInceptionFeatures('inception-v3-compat', ['2048', 'logits_unbiased'], antialias=True).eval().to(DEVICE)
    ref_matrix, _ = inception_features(extractor, ref_paths)
    real = dict(zip(cohort.prompt_id, ref_matrix, strict=True))
    feats, logits = {}, {}
    for s in SETTINGS:
        frame = retained.loc[retained.setting.eq(s['setting'])]
        f, y = inception_features(extractor, [image_path(row) for row in frame.itertuples()])
        feats.update(zip(frame.run_id, f, strict=True))
        logits.update(zip(frame.run_id, y, strict=True))
        print(f"Inception complete for {s['setting']} ({len(frame)} unflagged images)", flush=True)
    del extractor
    gc.collect()
    torch.cuda.empty_cache()
    retained['clip_cosine'] = measure_clip(retained)
    scores = retained.set_index('run_id').clip_cosine
    print('CLIP scoring complete', flush=True)

    model_names = [BASELINE, COMPARATOR]
    sweep_names = [s['setting'] for s in SWEEP]
    groups = {
        'model': (model_names, cohort),
        'sweep': (sweep_names, cohort.loc[cohort.in_sweep]),
    }
    comparisons = [('model', COMPARATOR, BASELINE)]
    comparisons.extend(('sweep', f'sd15_cfg{g:g}_penultimate', f'sd15_cfg{g:g}_last') for g in (1., 7.5, 12.))
    comparisons.extend(('sweep', f'sd15_cfg{g:g}_{layer}', f'sd15_cfg7.5_{layer}')
                       for layer in ('last', 'penultimate') for g in (1., 12.))

    paired_rows, robustness = [], []
    matched_frames = {}
    for label, (settings, prompts) in groups.items():
        frame, excluded = matched_cases(runs, scores, settings, prompts.prompt_id, SEEDS)
        matched_frames[label] = frame
        table = summarize_distribution(frame, runs.loc[runs.prompt_id.isin(prompts.prompt_id)],
                                       real, feats, logits, excluded, settings)
        table.to_csv(OUT / f'{label}_metrics.csv', index=False)
        contrasts = [(a, b) for tag, a, b in comparisons if tag == label]
        for a, b in contrasts:
            paired_rows.append(dict(experiment=label, **bootstrap_contrast(frame, a, b)))
            slices = {'pilot captions': frame.loc[frame.prompt_id.isin(prompts.loc[prompts.original_pilot, 'prompt_id'])],
                      'added captions': frame.loc[frame.prompt_id.isin(prompts.loc[~prompts.original_pilot, 'prompt_id'])]}
            slices.update({f'seed {seed}': frame.loc[frame.seed.eq(seed)] for seed in SEEDS})
            for name, subgroup in slices.items():
                robustness.append(dict(experiment=label, subset=name, **bootstrap_contrast(subgroup, a, b)))

    if not FRESH:
        # Recalculate the exact original mask and split ordering as a protocol cross-check.
        pilot_prompts = cohort.loc[cohort.original_pilot, 'prompt_id']
        pilot_rows, _ = matched_cases(runs, scores, [s['setting'] for s in SETTINGS], pilot_prompts, SEEDS[:2])
        audit_rows = []
        with ZipFile(ARCHIVE) as archive:
            original = pd.read_csv(archive.open('tables/all_metrics.csv')).set_index('setting')
        for setting, frame in pilot_rows.groupby('setting'):
            frame = frame.sort_values(['prompt_id', 'seed'])
            f = fid_score(np.stack([real[k] for k in pilot_prompts]), np.stack([feats[k] for k in frame.run_id]))
            inception, _ = inception_score(np.stack([logits[k] for k in frame.run_id]))
            c = frame.groupby('prompt_id').clip_cosine.mean().mean()
            audit_rows.append(dict(setting=setting, fid_error=f - original.loc[setting, 'fid'],
                                   is_error=inception - original.loc[setting, 'inception_score'],
                                   clip_error=c - original.loc[setting, 'clip_cosine_mean']))
        audit_frame = pd.DataFrame(audit_rows)
        assert audit_frame.fid_error.abs().max() < .05
        assert audit_frame.is_error.abs().max() < .02
        assert audit_frame.clip_error.abs().max() < .002
        audit_frame.to_csv(OUT / 'pilot_metric_reproduction.csv', index=False)
    pd.DataFrame(paired_rows).to_csv(OUT / 'paired_sensitivity.csv', index=False)
    pd.DataFrame(robustness).to_csv(OUT / 'robustness.csv', index=False)
    runs.assign(clip_cosine=runs.run_id.map(scores)).to_csv(OUT / 'generation_scores.csv', index=False)
    print('Expanded metrics complete', flush=True)

if __name__ == '__main__':
    run_evaluation()
