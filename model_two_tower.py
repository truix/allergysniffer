# model_two_tower.py
import torch, torch.nn as nn, lightning as L
from food_ds import CAL_STATS, MAC_STATS, KCAL_MU, KCAL_SIGMA
from towers.tower1_global import Tower1Global
from towers.tower2_ocr     import Tower2OCR

class TwoTowerNet(L.LightningModule):
    def __init__(self, n_allergens=10, lr=3e-4):
        super().__init__()
        self.save_hyperparameters(ignore=['n_allergens'])

        self.t1 = Tower1Global()          # 1280‑d
        self.t2 = Tower2OCR()             # 1280‑d
        self.embed_dim = 1280 + 1280

        # Heads ----------------------------------------------------------
        # kcal + macros (4 scalars)
        self.head_reg = nn.Sequential(
            nn.Linear(self.embed_dim, 512),
            nn.GELU(),
            nn.Linear(512, 4)
        )
        # allergen multi‑label
        self.head_allg = nn.Sequential(
            nn.Linear(self.embed_dim, 256),
            nn.GELU(),
            nn.Linear(256, n_allergens)
        )

        self.criterion_mse  = nn.MSELoss()
        self.criterion_bce  = nn.BCEWithLogitsLoss()
        self.lr = lr

    # ---------------- Lightning plumbing ----------------
    def _forward_feats(self, x64, x224):
        return torch.cat([self.t1(x64), self.t2(x224)], dim=1)

    def forward(self, x64, x224):
        z    = self._forward_feats(x64, x224)
        reg  = self.head_reg(z)          # [B,4]
        allg = self.head_allg(z)         # [B,10]
        return reg, allg

    def on_validation_epoch_start(self):
        # one‑shot flag so we don’t spam every val batch
        self._dump_once = True

    def _shared_step(self, batch, stage):
        x64, x224, kcal_z, macros_z, allg = batch
        reg, allg_pred = self(x64, x224)

        kcal_hat_z = reg[:, 0]
        macros_hat_z = reg[:, 1:]

        loss = (
                10 * self.criterion_mse(kcal_hat_z, kcal_z) +
                self.criterion_mse(macros_hat_z, macros_z) +
                self.criterion_bce(allg_pred, allg)
        )

        # ---- compute readable MAE -------------------------------------------------
        kcal_hat = kcal_hat_z * KCAL_SIGMA + KCAL_MU
        kcal = kcal_z * KCAL_SIGMA + KCAL_MU
        mae = (kcal_hat - kcal).abs().mean()

        # ---- DEBUG DUMP -----------------------------------------------------------
        if stage == 'val' and getattr(self, '_dump_once', False):
            self._dump_once = False
            print("\n--- DEBUG ---")
            print("kcal_hat_z  :", kcal_hat_z[:8].detach().cpu().numpy().round(3))
            print("kcal_z      :", kcal_z[:8].detach().cpu().numpy().round(3))
            print("kcal_hat    :", kcal_hat[:8].detach().cpu().numpy().round(1))
            print("kcal_target :", kcal[:8].detach().cpu().numpy().round(1))
            print("current MAE :", mae.item())
            print("head_reg ‖w‖:",
                  self.head_reg[0].weight.norm().item(), "\n--------------")

        # ---- logging --------------------------------------------------------------
        self.log(f'{stage}_loss', loss, batch_size=len(kcal_z))
        if stage == 'val':
            self.log('val_kcal_MAE', mae, prog_bar=True, batch_size=len(kcal_z))
        else:  # train
            self.log('train_kcal_MAE', mae, prog_bar=True, batch_size=len(kcal_z))

        return loss

    def training_step(self, batch, _):  return self._shared_step(batch, 'train')
    def validation_step(self, batch, _):return self._shared_step(batch, 'val')

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        return [opt], [sch]
