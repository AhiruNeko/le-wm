"""Optional local and remote dashboards for the MaskWM Records callback."""
import logging
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

log = logging.getLogger(__name__)


class Dashboards:
    def __init__(self, path, cfg):
        self.tb = self.run = None
        if cfg.tensorboard.enabled:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(str(path / 'tensorboard'), flush_secs=5)
                self.tb.add_text('config', '    ' + OmegaConf.to_yaml(cfg, resolve=True).replace('\n', '\n    '))
            except Exception:
                log.exception('TensorBoard unavailable; continuing with local records')
        if cfg.wandb.enabled:
            try:
                import wandb
                self.wb = wandb
                self.run = wandb.init(
                    project=cfg.wandb.project, entity=cfg.wandb.entity,
                    name=cfg.wandb.name or f'{path.parent.name}_{path.name}',
                    dir=str(path), mode=cfg.wandb.mode,
                    config=OmegaConf.to_container(cfg, resolve=True),
                    settings=wandb.Settings(init_timeout=30))
                self.run.define_metric('step')
                self.run.define_metric('*', step_metric='step')
            except Exception:
                log.exception('W&B unavailable; continuing with local records')

    def write(self, step, metrics, images=None, probs=None):
        if self.tb:
            for key, value in metrics.items():
                self.tb.add_scalar(key, value, step)
            for key, image in (images or {}).items():
                self.tb.add_image(key, image, step, dataformats='HWC')
            if probs is not None:
                self.tb.add_histogram('train/mask_probability', probs, step, bins=32)
        if self.run:
            data = dict(metrics, step=step)
            for key, image in (images or {}).items():
                data[key] = self.wb.Image(image)
            if probs is not None:
                data['train/mask_probability'] = self.wb.Histogram(probs, num_bins=32)
            self.run.log(data)

    def close(self, failed):
        if self.tb:
            self.tb.close()
        if self.run:
            self.run.finish(exit_code=int(failed))


@torch.no_grad()
def preview(enc, pixels, prefix, stage):
    with Image.open(str(prefix) + '.png') as png:
        pair = np.array(png.convert('RGB'))
    if stage == 'val':
        return {'val/original_mask': pair}
    from torchvision.utils import make_grid
    x = pixels[:4].float()
    bg = enc.bg[:4].float()
    std = x.new_tensor([.229, .224, .225])[:, None, None]
    mean = x.new_tensor([.485, .456, .406])[:, None, None]
    # Show the effective signed residual, centered on mid-gray.
    extra = torch.cat([.5 + (x - bg) * std * .5, bg * std + mean], dim=3)
    grid = make_grid(extra.clamp(0, 1), nrow=1)
    right = grid.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
    return {'train/original_mask_residual_background': np.concatenate([pair, right], axis=1)}
