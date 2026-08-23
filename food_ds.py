import json

import pandas as pd, torch, pathlib
from PIL import Image
from torchvision.transforms import (Compose, ToTensor, Normalize,
                                    RandomHorizontalFlip, RandomResizedCrop)

CAL_STATS  = dict(mu=250.0,  sigma=150.0)      # kcal / 100 g
MAC_STATS  = dict(mu=torch.tensor([12, 30, 7]),   # fat, carbs, protein
                  sigma=torch.tensor([10, 25, 5], dtype=torch.float32))
STATS = json.load(open('stats.json'))
KCAL_MU,  KCAL_SIGMA  = STATS['kcal']['mu'],           STATS['kcal']['sigma']
MACRO_MU = torch.tensor(STATS['macros']['mu'])
MACRO_SIG= torch.tensor(STATS['macros']['sigma'])
class FoodDataset(torch.utils.data.Dataset):
    def __init__(self, csv, train=True):
        self.df = pd.read_csv(csv, dtype={'barcode': str})

        # ---------- allergen cols ----------
        self.all_cols = [c for c in self.df.columns if c.startswith('all_')]
        self.df[self.all_cols] = (self.df[self.all_cols]
                                  .fillna(0)
                                  .astype('float32'))

        self.train = train
        self.t64 = Compose([
            RandomHorizontalFlip() if train else (lambda x: x),
            ToTensor(),
            Normalize((0.5,)*3, (0.5,)*3),
        ])
        self.t224 = Compose([
            RandomResizedCrop(224, scale=(0.9, 1.0)) if train else (lambda x: x),
            ToTensor(),
            Normalize((0.5,)*3, (0.5,)*3),
        ])

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img64  = Image.open(r.img_64).convert('RGB')
        img224 = Image.open(r.img_224).convert('RGB')

        kcal = (torch.tensor(r.kcal, dtype=torch.float32) - KCAL_MU) / KCAL_SIGMA

        # macros (3‑vec) →  z‑score
        macros_raw = torch.tensor([r.fat, r.carbs, r.protein], dtype=torch.float32)
        macros = (torch.tensor([r.fat, r.carbs, r.protein], dtype=torch.float32)
                  - MACRO_MU) / MACRO_SIG

        allergens = torch.tensor(r[self.all_cols].to_numpy(dtype='float32'),
                                 dtype=torch.float32)

        return self.t64(img64), self.t224(img224), kcal, macros, allergens

    def __len__(self):
        return len(self.df)