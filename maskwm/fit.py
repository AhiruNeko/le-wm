import os
import json
from pathlib import Path

import hydra
import lightning.pytorch as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf, open_dict
from train import lejepa_forward
from utils import get_column_normalizer, get_img_preprocessor
from module import SIGReg
from maskwm.monitor import Dashboards, preview
from maskwm.model import MaskEncoder


def forward(self, batch, stage, cfg):
    out = lejepa_forward(self, batch, stage, cfg)
    enc = self.model.encoder
    if enc.training:
        # One frame per trajectory at each time index.
        b, t = batch['pixels'].shape[:2]
        with torch.autocast(device_type=enc.bg.device.type, enabled=False):
            bg = enc.bg.float().reshape(b,t,-1).transpose(0,1)
            gram = bg @ bg.transpose(1,2)
            nuclear = torch.linalg.eigvalsh(gram).clamp_min(1e-6).sqrt().sum(-1).mean()
        area = enc.area.mean()
        # Sum over batch and pixels, then average over time like the nuclear norm.
        l1 = enc.residual_l1 / t
        out.update(bg_loss=nuclear, area_loss=area, residual_l1_loss=l1)
        out['loss'] = (out['loss'] + cfg.bg_weight * (nuclear + cfg.residual_l1_lambda * l1)
                       + cfg.area_weight * area)
        self.log('fit/total_loss', out['loss'], on_step=True)
    out['keep'] = enc.mask.mean()
    return out


class System(pl.LightningModule):
    def __init__(self, model, cfg):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.sigreg = SIGReg(**cfg.loss.sigreg.kwargs)

    def training_step(self, batch, batch_idx):
        return forward(self, batch, 'fit', self.cfg)

    def validation_step(self, batch, batch_idx):
        return forward(self, batch, 'val', self.cfg)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.cfg.optimizer.lr,
                                weight_decay=self.cfg.optimizer.weight_decay)
        return [opt], [torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.cfg.trainer.max_epochs)]


def dynamics_score(pred_loss, copy_loss):
    # A constant embedding has no meaningful relative improvement.
    return 1.0 - pred_loss / copy_loss if copy_loss > 1e-12 else None


class Records(pl.Callback):
    def __init__(self, path, interval):
        self.path, self.interval = path, interval

    dashboards = None

    def on_fit_start(self, trainer, pl_module):
        if trainer.is_global_zero:
            self.dashboards = Dashboards(self.path, pl_module.cfg)
        self.gradients = {}

    def teardown(self, trainer, pl_module, stage):
        if self.dashboards:
            self.dashboards.close(trainer.interrupted)
            self.dashboards = None

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        if not self.dashboards or trainer.global_step % pl_module.cfg.grad_interval:
            return
        enc = pl_module.model.encoder
        groups = dict(mask=enc.net.mask, residual=enc.net.residual, vit=enc.vit,
                      unet=[enc.net.enc1, enc.net.enc2, enc.net.bottom, enc.net.dec2, enc.net.dec1])
        for name, group in groups.items():
            layers = group if isinstance(group, list) else [group]
            norms = [p.grad.detach().norm() for layer in layers
                     for p in layer.parameters() if p.grad is not None]
            if norms:
                self.gradients['grad/' + name] = torch.stack(norms).norm().item()

    def on_validation_epoch_start(self, trainer, pl_module):
        self.val_sum, self.val_count = {}, 0

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.dashboards and self.val_count:
            means = {k: v / self.val_count for k, v in self.val_sum.items()}
            score = dynamics_score(means['val/pred_loss'], means['val/copy_loss'])
            if score is not None:
                means['val/dyn_score'] = score
            self.dashboards.write(trainer.global_step, means)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.lr = trainer.optimizers[0].param_groups[0]["lr"]

    def record(self, trainer, module, outputs, batch, i, stage):
        if not trainer.is_global_zero:
            return
        step = trainer.global_step
        row = dict(stage=stage, epoch=trainer.current_epoch, step=step, batch=i,
                   lr=getattr(self, 'lr', None))
        row.update({k: v.detach().item() for k,v in outputs.items() if 'loss' in k or k=='keep'})
        # Match the exact time pairs used by lejepa_forward, for logging only.
        with torch.no_grad():
            z = outputs['emb'].detach().float()
            delta = z[:, :module.cfg.history_size] - z[:, module.cfg.num_preds:]
            row['copy_loss'] = delta.square().mean().item()
        row['dyn_score'] = dynamics_score(row['pred_loss'], row['copy_loss'])
        if stage == 'train':
            row['weighted_residual_l1'] = (module.cfg.bg_weight * module.cfg.residual_l1_lambda
                                           * row['residual_l1_loss'])
        with (self.path/'metrics.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        prefix = self.path/f'{stage}_{step:08}_{i}'
        enc = module.model.encoder
        show = i == 0 and self.interval > 0 and trainer.current_epoch % self.interval == 0
        if show:
            enc.save(batch['pixels'].flatten(0,1), prefix, save_tensors=False)
        if self.dashboards and (self.dashboards.tb or self.dashboards.run):
            interval = module.cfg.tensorboard.image_every_batches
            live = (stage == 'train' and self.dashboards.tb is not None
                    and interval > 0 and i % interval == 0)
            images = preview(enc, batch['pixels'].flatten(0,1), stage) if show or live else None
            values = {f'{stage}/{k}': v for k,v in row.items() if 'loss' in k or k == 'keep'}
            values[stage + '/weighted_sigreg'] = row['sigreg_loss'] * module.cfg.loss.sigreg.weight
            if stage == 'train':
                if row['dyn_score'] is not None:
                    values['train/dyn_score'] = row['dyn_score']
                values.update(self.gradients, epoch=row['epoch'], lr=row['lr'])
                self.gradients.clear()
                values['train/weighted_bg'] = row['bg_loss'] * module.cfg.bg_weight
                values['train/weighted_residual_l1'] = row['weighted_residual_l1']
                values['train/weighted_area'] = row['area_loss'] * module.cfg.area_weight
                self.dashboards.write(step, values, images,
                                      enc.probs.cpu().numpy() if show else None,
                                      tb_only_images=not show)
            else:
                n = len(batch['pixels'])
                self.val_count += n
                for key, value in values.items():
                    self.val_sum[key] = self.val_sum.get(key, 0.) + n*value
                if images:
                    self.dashboards.write(step, {}, images)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.record(trainer, pl_module, outputs, batch, batch_idx, 'train')

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        self.record(trainer, pl_module, outputs, batch, batch_idx, 'val')


@hydra.main(version_base=None, config_path='config/train', config_name='lewm')
def run(cfg):
    pl.seed_everything(cfg.seed, workers=True)
    run_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop("name")
    cache_dir = os.environ.get("LOCAL_DATASET_DIR", None)
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )
    transforms = [get_img_preprocessor(source='pixels', target='pixels', img_size=cfg.img_size)]
    
    with open_dict(cfg):
        for col in cfg.data.dataset.keys_to_load:
            if col.startswith("pixels"):
                continue
            normalizer = get_column_normalizer(dataset, col, col)
            transforms.append(normalizer)

        cfg.model.action_encoder.input_dim = cfg.data.dataset.frameskip * dataset.get_dim("action")

    transform = spt.data.transforms.Compose(*transforms)
    dataset.transform = transform

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=rnd_gen
    )

    train = torch.utils.data.DataLoader(train_set, **cfg.loader,shuffle=True, drop_last=True, generator=rnd_gen)
    val = torch.utils.data.DataLoader(val_set, **cfg.loader, shuffle=False, drop_last=False)
    
    ##############################
    ##       model / optim      ##
    ##############################

    world_model = hydra.utils.instantiate(cfg.model)

    world_model.encoder = MaskEncoder(world_model.encoder)
    world_model = System(world_model, cfg)
    OmegaConf.save(cfg, run_dir/'config.yaml', resolve=True)
    torch.save(dict(train=train_set.indices, val=val_set.indices), run_dir/'split.pt')
    checkpoint = pl.callbacks.ModelCheckpoint(dirpath=run_dir, save_last="link",
                                              save_top_k=-1, every_n_epochs=1)
    trainer = pl.Trainer(**cfg.trainer, default_root_dir=run_dir,
                         callbacks=[Records(run_dir,cfg.preview_every_epochs), checkpoint],
                         num_sanity_val_steps=0, logger=False)
    trainer.fit(world_model, train_dataloaders=train, val_dataloaders=val, ckpt_path=cfg.resume)


if __name__ == '__main__':
    run()
