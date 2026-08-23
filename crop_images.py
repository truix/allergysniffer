#!/usr/bin/env python3
# crop_multiscale.py
import pandas as pd, pathlib, re, os, concurrent.futures as cf
from PIL import Image, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# -------- settings ----------
RAW_IMG_DIR = pathlib.Path('images')        # raw AWS hierarchy
OUT_ROOT    = pathlib.Path('.')             # put images_64 / images_224 here
SIZES       = [64, 224]                     # 64 for global, 224 for OCR
N_WORKERS   = os.cpu_count() or 8
# -----------------------------

BARCODE_RE = re.compile(r'(\d{3})/(\d{3})/(\d{3})/(\d{4})')

# 1) barcode → key map  (single scan of keys.txt)
key_map: dict[str, str] = {}
with open('keys.txt') as f:
    for line in f:
        key = line.strip().lstrip('data/')
        m = BARCODE_RE.search(key)
        if m:
            key_map[''.join(m.groups())] = key

# 2) dataset rows (keep barcodes as strings)
df = pd.read_csv('dataset.csv', dtype={'barcode': str})

# 3) ensure we only attempt each barcode once
df = df.drop_duplicates(subset='barcode')

# 4) create out dirs & helper that returns dest paths per size
for sz in SIZES:
    (OUT_ROOT / f'images_{sz}').mkdir(exist_ok=True, parents=True)

def dest_paths(barcode: str):
    return {sz: OUT_ROOT / f'images_{sz}' / f'{barcode}.jpg' for sz in SIZES}

# 5) build list of work items (skip if 224 crop already exists)
work = []
for r in df.itertuples():
    paths = dest_paths(r.barcode)
    if all(p.exists() for p in paths.values()):
        continue                      # already done
    src_key = key_map.get(r.barcode)
    if not src_key:
        continue
    work.append((r.barcode, RAW_IMG_DIR / src_key, paths))

print(f'Will crop {len(work):,} barcodes → {SIZES}')

# 6) crop function
def crop_job(args):
    barcode, src, outs = args
    if not src.exists():
        return False
    try:
        img = Image.open(src).convert('RGB')
    except Exception:
        return False
    # centre‑crop square
    side = min(img.size)
    left = (img.width - side) // 2
    img = img.crop((left, 0, left + side, side))
    for sz, dst in outs.items():
        if dst.exists():
            continue
        img.resize((sz, sz), Image.LANCZOS).save(dst, quality=90)
    return True

# 7) run with a thread‑pool
with cf.ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
    list(tqdm(pool.map(crop_job, work), total=len(work), desc='Cropping'))

# 8) add columns for the new 224‑size images and save back
df['img_64']  = df['barcode'].apply(lambda b: f'images_64/{b}.jpg')
df['img_224'] = df['barcode'].apply(lambda b: f'images_224/{b}.jpg')
df.to_csv('dataset.csv', index=False)

print('✅  Cropping done; dataset.csv updated with img_64 & img_224')
