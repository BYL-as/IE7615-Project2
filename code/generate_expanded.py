import gc
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline

from protocol import FRESH, MODELS, OUT, REVISIONS, ROOT, SETTINGS, STEPS, RESOLUTION, cases_for, prepare_cohort

BATCH_SIZE = 6

def noise_for(seed):
    return torch.randn((4, RESOLUTION // 8, RESOLUTION // 8),
                       generator=torch.Generator('cpu').manual_seed(seed), dtype=torch.float32)

@torch.inference_mode()
def synthesize(pipe, master_scheduler, setting, portion):
    prompts = [row.caption for row, seed in portion]
    device = 'cuda'
    has_cfg = setting['guidance'] > 1
    for caption in prompts:
        if len(pipe.tokenizer(caption, truncation=False).input_ids) > pipe.tokenizer.model_max_length:
            raise ValueError(f'Text encoder would truncate: {caption}')
    embedding, negative = pipe.encode_prompt(
        prompts, device, 1, has_cfg, negative_prompt=[''] * len(prompts),
        clip_skip=1 if setting['embedding'] == 'penultimate' else None,
    )
    # Diffusers 0.39.0 uses the final layer for negative embeddings even with clip_skip.
    noise = torch.stack([noise_for(seed) for row, seed in portion])
    pipe.scheduler = DDIMScheduler.from_config(master_scheduler, timestep_spacing='leading')
    torch.cuda.synchronize()
    start = time.monotonic()
    result = pipe(prompt_embeds=embedding, negative_prompt_embeds=negative,
                  latents=noise.to(device, torch.float16), guidance_scale=setting['guidance'],
                  num_inference_steps=STEPS, eta=0., height=RESOLUTION, width=RESOLUTION)
    torch.cuda.synchronize()
    return result, noise, time.monotonic() - start

def generate_expanded():
    cohort = prepare_cohort()
    images = ROOT / 'new_images'
    records = ROOT / 'new_records'
    images.mkdir(exist_ok=True)
    records.mkdir(exist_ok=True)
    metadata = {
        'device': torch.cuda.get_device_name(), 'cuda': torch.version.cuda,
        'packages': {key: version(key) for key in [
            'torch', 'torchvision', 'diffusers', 'transformers', 'torchmetrics', 'torch-fidelity', 'numpy', 'Pillow'
        ]}, 'revisions': REVISIONS, 'batch_size_target': BATCH_SIZE,
    }
    saved_metadata = ROOT / 'expanded_environment.json'
    if saved_metadata.exists() and any(records.glob('*.json')):
        assert metadata == json.loads(saved_metadata.read_text()), 'Use the same runtime environment to resume.'
    saved_metadata.write_text(json.dumps(metadata, indent=2) + '\n')
    for model, repo in MODELS.items():
        settings = [s for s in SETTINGS if s['model'] == model]
        pending = []
        for setting in settings:
            all_cases = list(cases_for(setting['setting'], cohort))
            remaining = []
            for row, seed in all_cases:
                identity = f"{setting['setting']}_{row.prompt_id}_s{seed}"
                path = records / (identity + '.json')
                if path.exists():
                    saved = json.loads(path.read_text())
                    assert sha256((images / (identity + '.png')).read_bytes()).hexdigest() == saved['image_sha256']
                else:
                    remaining.append((row, seed))
            if remaining:
                pending.append((setting, all_cases, remaining))
        if not pending:
            continue
        print('Loading', repo, flush=True)
        pipe = StableDiffusionPipeline.from_pretrained(
            repo, revision=REVISIONS[model], torch_dtype=torch.float16,
        ).to('cuda')
        assert pipe.safety_checker is not None
        pipe.set_progress_bar_config(disable=True)
        master = dict(pipe.scheduler.config)
        for setting, all_cases, remaining in pending:
            i = 0
            batch_size = BATCH_SIZE
            while i < len(remaining):
                batch = remaining[i:i + batch_size]
                try:
                    result, noise, elapsed = synthesize(pipe, master, setting, batch)
                except torch.cuda.OutOfMemoryError:
                    if batch_size == 1:
                        raise
                    batch_size = max(1, batch_size // 2)
                    gc.collect()
                    torch.cuda.empty_cache()
                    continue
                for j, ((row, seed), image, flag) in enumerate(zip(batch, result.images, result.nsfw_content_detected, strict=True)):
                    run_id = f"{setting['setting']}_{row.prompt_id}_s{seed}"
                    path = images / (run_id + '.png')
                    image.save(path)
                    record = dict(setting, run_id=run_id, prompt_id=row.prompt_id, prompt=row.caption,
                                  seed=seed, safety_flagged=bool(flag), source='fresh' if FRESH else 'extension',
                                  initial_noise_sha256=sha256(noise[j].numpy().tobytes()).hexdigest(),
                                  image_sha256=sha256(path.read_bytes()).hexdigest(), model_revision=REVISIONS[model])
                    dest = records / (run_id + '.json')
                    tmp = dest.with_suffix('.tmp')
                    tmp.write_text(json.dumps(record) + '\n')
                    tmp.replace(dest)
                i += len(batch)
                complete = len(all_cases) - len(remaining) + i
                print(f"{setting['setting']} {complete}/{len(all_cases)} new ({elapsed / len(batch):.2f} s/image)", flush=True)
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    print('Generation complete', flush=True)

if __name__ == '__main__':
    generate_expanded()
