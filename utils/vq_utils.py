import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# -------------------------------------------------
# Clean-image VQ Encoder (used as a PRIOR)
# -------------------------------------------------
class CleanVQEncoder(nn.Module):
    def __init__(self, in_ch=3, embed_dim=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, embed_dim, 4, 2, 1)
        )

    def forward(self, x):
        if x.dim() == 3:  # (C, H, W)
            x = x.unsqueeze(0)  # (1, C, H, W)

        z = self.encoder(x)
        B, C, H, W = z.shape
        return z.flatten(2).transpose(1, 2),(H,W)  # (B, L, C)
        # z = self.encoder(x)
        # B, C, H, W = z.shape
        # return z.flatten(2).transpose(1, 2)  # (B, L, C)

class CleanVQDecoder(nn.Module):
    def __init__(self, embed_dim=3, out_ch=3):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, out_ch, 4, 2, 1),
        )

    def forward(self, z_q, H, W):
        B, L, C = z_q.shape
        z_q = z_q.transpose(1, 2).view(B, C, H, W)
        return self.decoder(z_q)
# -------------------------------------------------
# Token-based Vector Quantizer
# -------------------------------------------------
class VQTokenQuantizer(nn.Module):
    def __init__(self, n_e=1024, e_dim=3, beta=0.25):
        super().__init__()
        self.codebook = nn.Embedding(n_e, e_dim)
        self.codebook.weight.data.uniform_(-1 / n_e, 1 / n_e)
        self.beta = beta

    def forward(self, z, update=True):
        """
        z: (B, L, C)
        """
        if isinstance(z, tuple):
        	z = z[0]
        B, L, C = z.shape
        flat = z.reshape(-1, C)

        dist = (
            flat.pow(2).sum(1, keepdim=True)
            - 2 * flat @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(1)
        )

        idx = dist.argmin(dim=1)
        quant = self.codebook(idx).view(B, L, C)

        if update:
            loss = (
                F.mse_loss(quant.detach(), z) +
                self.beta * F.mse_loss(quant, z.detach())
            )
            quant = z + (quant - z).detach()
        else:
            loss = torch.tensor(0.0, device=z.device)
            quant = quant.detach()

        return quant, loss
