import os
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from utils.vq_utils import CleanVQEncoder, VQTokenQuantizer, CleanVQDecoder
from dataset.dataset_derain_drop import get_clean_training_data


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CHECKPOINT = "/home/dr-suresh/AST-main/checkpoints/vq_derain_prior.pth"

IMG_DIR = "/home/dr-suresh/AST-main/rain_dataset/train"

IMG_OPTIONS = {
    "patch_size": 256
}

BATCH_SIZE = 1


# ---------------------------------------------------------
# Load dataset
# ---------------------------------------------------------
dataset = get_clean_training_data(
    rgb_dir=IMG_DIR,
    img_options=IMG_OPTIONS
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)


# ---------------------------------------------------------
# Create models
# ---------------------------------------------------------
encoder = CleanVQEncoder(
    in_ch=3,
    embed_dim=64
).to(DEVICE)

vq = VQTokenQuantizer(
    n_e=1024,
    e_dim=64
).to(DEVICE)

decoder = CleanVQDecoder(
    embed_dim=64,
    out_ch=3
).to(DEVICE)

# ---------------------------------------------------------
# Load checkpoint
# ---------------------------------------------------------
checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

encoder.load_state_dict(checkpoint["encoder"])
vq.codebook.load_state_dict(checkpoint["codebook"])
decoder.load_state_dict(checkpoint["decoder"])

encoder.eval()
vq.eval()
decoder.eval()


# ---------------------------------------------------------
# Test
# ---------------------------------------------------------
with torch.no_grad():

    clean = next(iter(loader))

    clean = clean.to(DEVICE)

    # Encoder
    z, (H, W) = encoder(clean)

    # Vector quantization
    z_q, vq_loss = vq(z, update=False)

    # Decoder
    recon = decoder(z_q, H, W)

    # Reconstruction error
    recon_loss = torch.nn.functional.l1_loss(
        recon,
        clean
    )

    print("=" * 60)
    print("VQ PRIOR TEST")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Input shape:", clean.shape)
    print("Latent shape:", z.shape)
    print("Quantized shape:", z_q.shape)
    print("VQ Loss:", vq_loss.item())
    print("Reconstruction L1:", recon_loss.item())

    # -----------------------------------------------------
    # Save images
    # -----------------------------------------------------

    original = clean[0].detach().cpu()
    reconstructed = recon[0].detach().cpu()

    # CHW -> HWC
    original = original.permute(1, 2, 0).numpy()
    reconstructed = reconstructed.permute(1, 2, 0).numpy()

    # Clamp
    original = original.clip(0, 1)
    reconstructed = reconstructed.clip(0, 1)

    os.makedirs("vq_test_results", exist_ok=True)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(original)
    plt.title("Original Clean Image")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(reconstructed)
    plt.title("VQ Reconstruction")
    plt.axis("off")

    plt.tight_layout()

    output_path = "vq_test_results/reconstruction.png"

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output_path)
