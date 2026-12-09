from hashlib import sha256
from io import BytesIO
import json
import os
import time
from zipfile import ZipFile

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
import pyarrow.parquet as pq

from protocol import DATASET, DATASET_REVISION, FRESH, INPUTS, ROOT, prepare_cohort

def download_references():
    cohort = prepare_cohort()
    refs = ROOT / 'reference'
    refs.mkdir(exist_ok=True)
    if not FRESH:
        with ZipFile(INPUTS) as z:
            for row in cohort.loc[cohort.original_pilot].itertuples(index=False):
                (refs / f'{row.prompt_id}.jpg').write_bytes(z.read(row.image_path))
    candidates = cohort if FRESH else cohort.loc[~cohort.original_pilot]
    wanted = {r.original_filename: r for r in candidates.itertuples(index=False)}
    files = sorted(f for f in HfApi().list_repo_files(DATASET, repo_type='dataset', revision=DATASET_REVISION)
                   if f.endswith('.parquet') and 'test-' in f)
    assert files, 'No Flickr30k parquet shards found'
    recovered_from = {}
    for shard in files:
        if not wanted:
            break
        print('Checking', shard, 'for', len(wanted), 'remaining references', flush=True)
        for attempt in range(3):
            try:
                path = hf_hub_download(DATASET, shard, repo_type='dataset',
                                       revision=DATASET_REVISION, token=False)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            names = parquet.read_row_group(group, columns=['filename']).column('filename').to_pylist()
            search = [(i, name) for i, name in enumerate(names) if name in wanted]
            if not search:
                continue
            shard_rows = parquet.read_row_group(group, columns=['image', 'caption']).take([i for i, n in search])
            for (_, name), record in zip(search, shard_rows.to_pylist(), strict=True):
                row = wanted.pop(name)
                assert row.caption in [' '.join(c.split()) for c in record['caption']]
                with Image.open(BytesIO(record['image']['bytes'])) as im:
                    original = ImageOps.exif_transpose(im).convert('RGB')
                    reference = ImageOps.pad(original, (256, 256), method=Image.Resampling.LANCZOS,
                                             color=(0, 0, 0), centering=(.5, .5))
                reference.save(refs / f'{row.prompt_id}.jpg', format='JPEG', quality=90)
                recovered_from[row.prompt_id] = shard
    if wanted:
        raise FileNotFoundError(f'Could not recover selected references {sorted(wanted)}')
    metadata = {'dataset_revision': DATASET_REVISION,
                'added_reference_shards': recovered_from,
                'reference_sha256': {p.stem: sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(refs.glob('E*.jpg'))}}
    assert set(metadata['reference_sha256']) == set(cohort.prompt_id)
    (ROOT / 'reference_audit.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'All {len(cohort)} references verified', flush=True)

if __name__ == '__main__':
    download_references()
