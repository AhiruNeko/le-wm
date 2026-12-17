"""Run from repository root with python -m maskwm.verify."""
import torch
from stable_pretraining.backbone.utils import vit_hf
from maskwm.model import MaskEncoder


def main():
    torch.manual_seed(42)
    vit = vit_hf(size="tiny", patch_size=14, image_size=224,
                 pretrained=False, use_mask_token=False)
    enc = MaskEncoder(vit).cuda()
    x = torch.randn(2, 3, 224, 224, device="cuda")
    enc.train()
    enc.vit.eval()
    enc.net.eval()  # Use identical BatchNorm statistics for both attention paths.
    dense = enc(x).last_hidden_state[:, 0]
    mask = enc.mask.clone()
    grad = torch.autograd.grad(dense[:, 0].sum(), enc.net.mask.weight)[0]
    assert grad.isfinite().all() and grad.abs().sum() > 0
    with torch.no_grad():
        enc.eval()
        sparse = enc(x).last_hidden_state[:, 0]
        torch.testing.assert_close(mask, enc.mask)
        torch.testing.assert_close(dense, sparse, atol=2e-5, rtol=2e-4)
        print('mask gradient norm', grad.norm().item(),
              'max CLS error', (dense-sparse).abs().max().item())


if __name__ == '__main__':
    main()
