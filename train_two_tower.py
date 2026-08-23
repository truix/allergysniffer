# train_two_tower.py
import lightning as L, torch
from torch.utils.data import DataLoader, random_split
torch.set_float32_matmul_precision('high')
from food_ds import FoodDataset
from model_two_tower import TwoTowerNet

BATCH = 128                    # fits easily in fp16 on RTX 5090

def make_loaders(csv_path, batch=BATCH):
    ds_full = FoodDataset(csv_path, train=True)
    train_len = int(0.9 * len(ds_full))
    val_len   = len(ds_full) - train_len
    train_ds, val_ds = random_split(ds_full, [train_len, val_len])

    dl = DataLoader(train_ds, batch_size=512, shuffle=True)
    x64, x224, kcal_z, *_ = next(iter(dl))
    print(kcal_z.mean(), kcal_z.std())

    train_dl = DataLoader(train_ds, batch, shuffle=True,
                          num_workers=8, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch, shuffle=False,
                          num_workers=8, pin_memory=False)
    return train_dl, val_dl

if __name__ == '__main__':
    train_dl, val_dl = make_loaders('dataset.csv')

    model = TwoTowerNet()
    trainer = L.Trainer(
        max_epochs=8,
        precision="16-mixed",  # new enum style
        devices=1,
        logger=False,  # avoid OmegaConf dependency unless you upgraded
        gradient_clip_val=1.0,
        log_every_n_steps=25
    )
    trainer.fit(model, train_dl, val_dl)
