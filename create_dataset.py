#!/usr/bin/env python3
# create_dataset_v2.py
import gzip, json, re, pathlib, concurrent.futures as cf
import pandas as pd
from PIL import Image
from tqdm import tqdm

DUMP_PATH = 'products.jsonl.gz'
RAW_IMG_DIR  = pathlib.Path('images')      # original AWS layout
CROP_DIR     = pathlib.Path('images_64')   # 64×64 crops
CROP_DIR.mkdir(parents=True, exist_ok=True)

KEEP_VARS = ('energy_100g','fat_100g','carbohydrates_100g','proteins_100g')
BARCODE_RE = re.compile(r'(\d{3})/(\d{3})/(\d{3})/(\d{4})')

# ----------------------------------------------------------------------
# 1. Build the target‑barcode set from keys.txt  (~0.4 s for 100 k rows)
# ----------------------------------------------------------------------
keys_df = pd.read_csv('keys.txt', header=None, names=['key'])

def extract_barcode(path: str) -> str | None:
    m = BARCODE_RE.search(path)
    return ''.join(m.groups()) if m else None

keys_df['barcode'] = keys_df['key'].map(extract_barcode)
keys_df.dropna(subset=['barcode'], inplace=True)
target_barcodes: set[str] = set(keys_df['barcode'])
print(f'Target images: {len(target_barcodes):,}')

# Map barcode → S3 key so we later know where the raw file lives
barcode_to_key = dict(zip(keys_df['barcode'], keys_df['key']))

# ----------------------------------------------------------------------
# 2. Stream‑scan the JSONL and keep only lines we care about
# ----------------------------------------------------------------------
records: list[dict] = []
with gzip.open(DUMP_PATH, 'rt', encoding='utf-8', errors='replace') as f:
    for line in tqdm(f, desc='Scanning dump'):
        # Fast pre‑filter: pull the "code" field with a cheap substring search
        # This avoids a json.loads() on 80 % of lines.
        idx = line.find('"code"')
        if idx == -1:
            continue
        code = line[idx+8:idx+21]           # 13 chars after "code":"
        if code not in target_barcodes:
            continue

        # Now parse the JSON *once we know it's relevant*
        try:
            j = json.loads(line)
        except json.JSONDecodeError:
            continue
        n = j.get('nutriments', {})
        if not all(k in n and n[k] is not None for k in KEEP_VARS):
            continue

        records.append({
            'barcode' : code,
            'kcal'    : n['energy_100g'],
            'fat'     : n['fat_100g'],
            'carbs'   : n['carbohydrates_100g'],
            'protein' : n['proteins_100g'],
            'ingredients': j.get('ingredients_text') or
                           j.get('ingredients_text_en') or '',
            's3_key'  : barcode_to_key[code],
            'img_loc' : f'images_64/{code}.jpg'
        })

print(f'Products matched: {len(records):,}')

df = pd.DataFrame(records)

# ----------------------------------------------------------------------
# 3. Crop / resize images (thread pool – ~30 s for 100 k on an 8‑core CPU)
# ----------------------------------------------------------------------
def process_row(row):
    src = RAW_IMG_DIR / row.s3_key
    dst = CROP_DIR    / f'{row.barcode}.jpg'
    if dst.exists() or not src.exists():
        return
    try:
        im = Image.open(src).convert('RGB')
    except Exception:
        return
    side = min(im.size)
    left = (im.width - side) // 2
    im = im.crop((left, 0, left + side, side)).resize((64, 64), Image.LANCZOS)
    im.save(dst, quality=90)

with cf.ThreadPoolExecutor(max_workers=8) as pool:
    list(tqdm(pool.map(process_row, df.itertuples()), total=len(df),
              desc='Cropping images'))

# ----------------------------------------------------------------------
# 4. Write the master CSV
# ----------------------------------------------------------------------
df.to_csv('dataset.csv', index=False,
          columns=['barcode','img_loc','kcal','fat','carbs','protein','ingredients'])
print('✅  dataset.csv rows:', len(df))
