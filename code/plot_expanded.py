"""Render the evaluation results and the preselected multi-seed comparison."""
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np
import pandas as pd
from PIL import Image

from protocol import BASELINE, COMPARATOR, OUT, ROOT, SEEDS

COLORS = ['#245574', '#b95a38']
VISUAL_CASES = ['E051', 'E052']

def model_plot(models, plots):
    labels = ['SD 1.5', 'SD 1.4']
    models = models.set_index('setting').loc[[BASELINE, COMPARATOR]]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.55), layout='constrained')
    fields = [('fid', 'FID ↓', 2), ('inception_score', 'Inception Score ↑', 2),
              ('clip_cosine_mean', 'Mean CLIP cosine ↑', 4)]
    for axis, (field, title, digits) in zip(axes, fields):
        values = models[field].to_numpy()
        errors = models.inception_split_std.to_numpy() if field == 'inception_score' else np.zeros(2)
        bars = axis.bar(labels, values, yerr=errors if field == 'inception_score' else None,
                        capsize=3, width=.58, color=COLORS)
        scale = max(values + errors)
        axis.set_ylim(0, 1.18 * scale)
        axis.set_title(title, loc='left', fontsize=11, weight='bold')
        for bar, value, error in zip(bars, values, errors):
            axis.text(bar.get_x() + bar.get_width()/2, value + error + .028 * scale,
                      f'{value:.{digits}f}', ha='center', va='bottom', fontsize=10)
    count = int(models.iloc[0].n_generated)
    real = int(models.iloc[0].n_real)
    fig.suptitle(f'Checkpoint comparison on {real} Flickr30k captions and {count} matched generations per model',
                 fontsize=12, weight='bold')
    fig.supxlabel('Guidance 7.5 and final CLIP layer. Inception Score bars show split standard deviation.', fontsize=9)
    fig.savefig(plots / 'model_comparison.png', dpi=170)
    plt.close(fig)

def sweep_plot(sweep, plots):
    fields = [('fid', 'FID ↓'), ('inception_score', 'Inception Score ↑'), ('clip_cosine_mean', 'Mean CLIP cosine ↑')]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.55), layout='constrained')
    for layer, label, color in zip(['last', 'penultimate'], ['Final', 'Penultimate'], COLORS):
        rows = sweep.loc[sweep.embedding.eq(layer)].sort_values('guidance')
        for axis, (field, title) in zip(axes, fields):
            axis.plot(rows.guidance, rows[field], marker='o', linewidth=1.7, color=color, label=label)
            axis.set_title(title, loc='left', fontsize=11, weight='bold')
            axis.set_xlabel('Guidance scale')
            axis.set_xticks([1, 7.5, 12])
            axis.grid(axis='y', alpha=.24)
    axes[0].legend(frameon=False, title='CLIP text layer')
    fig.suptitle('Stable Diffusion 1.5 response to guidance and embedding choice', fontsize=12, weight='bold')
    n = int(sweep.iloc[0].n_generated)
    real = int(sweep.iloc[0].n_real)
    fig.supxlabel(f'{real} Flickr30k captions and {n} matched generations per setting', fontsize=9)
    fig.savefig(plots / 'parameter_sensitivity.png', dpi=170)
    plt.close(fig)

def robustness_plot(paired, checks, plots):
    ordered = ['All prompts', 'Pilot captions', 'Added captions', 'Seed 103', 'Seed 1103', 'Seed 2103']
    contrasts = [
        (COMPARATOR, BASELINE, 1, 'SD 1.4 minus SD 1.5\nGuidance 7.5, final layer'),
        ('sd15_cfg1_last', BASELINE, -1, 'Guidance 7.5 minus 1\nFinal layer'),
        ('sd15_cfg7.5_penultimate', BASELINE, -1, 'Final minus penultimate\nGuidance 7.5'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.25), sharey=True, layout='constrained')
    for axis, (a, b, sign, title) in zip(axes, contrasts):
        center = paired.loc[paired.setting_a.eq(a) & paired.setting_b.eq(b)].assign(subset='All prompts')
        variants = checks.loc[checks.setting_a.eq(a) & checks.setting_b.eq(b)].copy()
        variants['subset'] = variants.subset.str.capitalize()
        subset = pd.concat([center, variants]).set_index('subset').loc[ordered]
        for y, row in enumerate(subset.itertuples()):
            x = sign * row.clip_delta_a_minus_b
            low, high = sorted([sign * row.ci_low, sign * row.ci_high])
            axis.errorbar(x, y, xerr=[[max(0, x - low)], [max(0, high - x)]], marker='o',
                          color=COLORS[0] if y == 0 else COLORS[1], markersize=5, capsize=3)
        axis.set_yticks(range(len(ordered)), ordered)
        axis.set_ylim(len(ordered) - .5, -.5)
        axis.axvline(0, color='#707070', linewidth=.8, linestyle='--')
        axis.set_title(title, fontsize=10, weight='bold')
        axis.set_xlabel('CLIP cosine difference')
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        axis.grid(axis='x', alpha=.18)
    fig.suptitle('Do the prompt-alignment findings hold across captions and seeds?', fontsize=12, weight='bold')
    fig.supxlabel('Dots show mean paired differences. Lines show 95% prompt-level bootstrap intervals.', fontsize=9)
    fig.savefig(plots / 'robustness.png', dpi=170)
    plt.close(fig)

def visual_plot(cohort, scored, plots):
    view = scored.set_index(['prompt_id', 'setting', 'seed'])
    cohort = cohort.set_index('prompt_id')
    fig = plt.figure(figsize=(9.6, 10.3), layout='constrained')
    grid = fig.add_gridspec(6, 4, height_ratios=[.19, 1, 1, .19, 1, 1])
    for case_index, pid in enumerate(VISUAL_CASES):
        i = 3 * case_index
        caption = ' '.join(cohort.loc[pid, 'caption'].split()).replace(' .', '.').replace(' ;', ';')
        title = fig.add_subplot(grid[i, :])
        title.axis('off')
        title.text(.5, .44, fill(f'{pid}  {caption}', 94), ha='center', va='center', fontsize=10.5, weight='bold')
        reference = fig.add_subplot(grid[i+1:i+3, 0])
        with Image.open(ROOT / 'reference' / f'{pid}.jpg') as im:
            reference.imshow(im.convert('RGB'))
        reference.set_title('Flickr30k reference', fontsize=9)
        reference.axis('off')
        for j, (setting, model) in enumerate([(BASELINE, 'SD 1.5'), (COMPARATOR, 'SD 1.4')]):
            for column, seed in enumerate(SEEDS, 1):
                axis = fig.add_subplot(grid[i+1+j, column])
                row = view.loc[pid, setting, seed]
                if row.safety_flagged:
                    axis.set_box_aspect(1)
                    axis.text(.5, .5, 'Safety-filtered', ha='center', va='center', transform=axis.transAxes)
                else:
                    source = ROOT / 'new_images' / f'{row.run_id}.png'
                    with Image.open(source) as im:
                        image = im.convert('RGB')
                        image.thumbnail((380, 380), Image.Resampling.LANCZOS)
                        axis.imshow(image)
                axis.set_title(f'{model}  ·  Seed {seed}', fontsize=9)
                axis.axis('off')
    fig.suptitle('Two added Flickr30k captions across three matched seeds', fontsize=13, weight='bold')
    fig.savefig(plots / 'prompt_alignment.png', dpi=150)
    plt.close(fig)

def plot_all():
    plt.rcParams.update({'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False})
    plots = OUT / 'plots'
    plots.mkdir(exist_ok=True)
    cohort = pd.read_csv(OUT / 'evaluation_prompts.csv')
    models = pd.read_csv(OUT / 'model_metrics.csv')
    sweep = pd.read_csv(OUT / 'sweep_metrics.csv')
    paired = pd.read_csv(OUT / 'paired_sensitivity.csv')
    checks = pd.read_csv(OUT / 'robustness.csv')
    scores = pd.read_csv(OUT / 'generation_scores.csv')
    model_plot(models, plots)
    sweep_plot(sweep, plots)
    robustness_plot(paired, checks, plots)
    visual_plot(cohort, scores, plots)

if __name__ == '__main__':
    plot_all()
