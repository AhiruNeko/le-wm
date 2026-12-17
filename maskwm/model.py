import torch
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace
from torchvision.utils import save_image


def block(in_channels, hidden, out_channels):
    layers = []
    for i, o in ((in_channels, hidden), (hidden, out_channels)):
        layers.extend([nn.Conv2d(i, o, 3, padding=1, bias=False),
                       nn.BatchNorm2d(o), nn.ReLU()])
    return nn.Sequential(*layers)


class DualFrame(nn.Module):
    """Takeda & Sakai (2024), Fig. 1, with a parallel MaskWM head."""
    def __init__(self):
        super().__init__()
        c = 16
        self.enc1 = block(3, c, c)
        self.enc2 = block(c, 2*c, 2*c)
        self.pool = nn.MaxPool2d(2)
        self.bottom = block(2*c, 4*c, 2*c)
        self.dec2 = block(4*c, 2*c, c)
        self.dec1 = block(2*c, c, c)
        self.residual = nn.Conv2d(c, 1, 1)
        self.mask = nn.Conv2d(c, 1, 14, 14)

    @staticmethod
    def merge(skip, pooled, decoded):
        # Fig. 1 marks the pooled path with minus and the decoder with plus.
        correction = F.interpolate(decoded - pooled, scale_factor=2, mode="nearest")
        return torch.cat((skip, correction), dim=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool(e1)
        e2 = self.enc2(p1)
        p2 = self.pool(e2)
        d2 = self.dec2(self.merge(e2, p2, self.bottom(p2)))
        return self.dec1(self.merge(e1, p1, d2))


class MaskEncoder(nn.Module):
    def __init__(self, vit):
        super().__init__()
        self.vit = vit
        self.net = DualFrame()
        self.preview = None
        self.calls = 0

    def dense(self, x, gate):
        for layer in self.vit.encoder.layer:
            a = layer.attention.attention
            h = layer.layernorm_before(x)
            def heads(proj):
                return proj(h).unflatten(-1, (a.num_attention_heads, -1)).transpose(1, 2)
            q, k, v = map(heads, (a.query, a.key, a.value))
            scores = (q @ k.transpose(-1,-2)).float() * a.scaling
            weights = scores.softmax(-1) * gate[:, None, None, :]
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-30)
            z = F.dropout(weights, a.dropout_prob, self.training).to(v.dtype) @ v
            x = x + layer.attention.output(z.transpose(1,2).flatten(2), x)
            x = layer.output(layer.intermediate(layer.layernorm_after(x)), x)
        return x

    def forward(self, pixels, **kwargs):
        features = self.net(pixels)
        p = self.net.mask(features).float().sigmoid()
        m = (p >= .5).float() + (p - p.detach())
        self.mask = m.detach()
        gate = F.pad(m.flatten(1), (1,0), value=1)
        x = self.vit.embeddings(pixels)
        if self.training:
            self.probs = p.detach()
            correction = F.interpolate(m, scale_factor=14) * self.net.residual(features).float()
            self.bg = pixels - correction
            self.residual_l1 = correction.abs().sum()
            self.area = m.flatten(1).mean(1)
            x = self.dense(x, gate)
        else:
            # Compact each sequence, batch equal lengths without padding.
            out = x.new_empty(len(x), 1, x.size(-1))
            lengths = gate.sum(1).long()
            for n in lengths.unique().tolist():
                idx = torch.where(lengths == n)[0]
                tokens = x[idx][gate[idx].bool()].reshape(len(idx), n, -1)
                out[idx] = self.vit.encoder(tokens).last_hidden_state[:, :1].to(out.dtype)
            x = out
            if self.preview is not None and self.calls < 12:
                self.save(pixels, self.preview / f"{self.calls:03}_{'current' if self.calls%2 else 'goal'}")
            self.calls += 1
        return SimpleNamespace(last_hidden_state=self.vit.layernorm(x))

    @torch.no_grad()
    def preview_pair(self, pixels):
        x = pixels[:4].float().cpu()
        rgb = (x * torch.tensor([.229,.224,.225])[:,None,None] +
               torch.tensor([.485,.456,.406])[:,None,None]).clamp(0,1)
        mask = self.mask[:4].cpu()
        shade = .65 * (1 - F.interpolate(mask, scale_factor=14))
        overlay = rgb*(1-shade) + shade*torch.tensor([.15,.24,.6])[:,None,None]
        return torch.cat([rgb, overlay], 3)

    @torch.no_grad()
    def save(self, pixels, path, *, save_tensors=True):
        save_image(self.preview_pair(pixels), str(path)+'.png', nrow=1)
        if save_tensors:
            torch.save(dict(pixels=pixels[:4].float().cpu(), mask=self.mask[:4].cpu()), str(path)+'.pt')
