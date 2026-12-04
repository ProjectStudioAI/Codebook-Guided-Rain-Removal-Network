import torch
from torch.utils.data import DataLoader
from utils.vq_utils import CleanVQEncoder, CleanVQDecoder
from dataset.dataset_derain_drop import get_clean_training_data
import os

device = 'cuda'

# ============================================================
# CLEAN AUTOENCODER OVERFIT TEST
# NO VQ
# ============================================================

img_options = {
    'patch_size': 256
}

clean_dataset = get_clean_training_data(
    rgb_dir='/home/dr-suresh/AST-main/rain_dataset/train',
    img_options=img_options
)

loader = DataLoader(
    clean_dataset,
    batch_size=1,
    shuffle=False
)

# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

encoder = CleanVQEncoder(
    in_ch=3,
    embed_dim=64
).to(device)

decoder = CleanVQDecoder(
    embed_dim=64,
    out_ch=3
).to(device)

# ------------------------------------------------------------
# Optimizer
# ------------------------------------------------------------

optimizer = torch.optim.Adam(
    list(encoder.parameters()) +
    list(decoder.parameters()),
    lr=1e-3
)

# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

num_epochs = 1000

for epoch in range(num_epochs):

    epoch_loss = 0.0

    for clean in loader:

        clean = clean.to(device)

        # Encoder
        z, (H, W) = encoder(clean)

        # NO VQ
        recon = decoder(z, H, W)

        # Reconstruction loss
        recon_loss = torch.nn.functional.l1_loss(
            recon,
            clean
        )

        optimizer.zero_grad()
        recon_loss.backward()
        optimizer.step()

        epoch_loss += recon_loss.item()

    epoch_loss /= len(loader)

    if epoch % 20 == 0:
        print(
            f"Epoch {epoch:4d} | "
            f"L1 Loss: {epoch_loss:.6f}"
        )

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

os.makedirs('checkpoints', exist_ok=True)

torch.save(
    {
        'encoder': encoder.state_dict(),
        'decoder': decoder.state_dict()
    },
    'checkpoints/continuous_ae_overfit.pth'
)

print("\nTraining finished.")
print("Saved: checkpoints/continuous_ae_overfit.pth")
