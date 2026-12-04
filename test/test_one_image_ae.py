import os
import glob
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

from utils.vq_utils import CleanVQEncoder, CleanVQDecoder


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GT_DIR = "/home/dr-suresh/AST-main/rain_dataset/train/gt"

CHECKPOINT = (
    "/home/dr-suresh/AST-main/checkpoints/"
    "continuous_ae_one_image_best.pth"
)

IMAGE_SIZE = 256

OUTPUT_DIR = "ae_one_image_test"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Find the same first image
# ============================================================

extensions = [
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.bmp"
]

image_files = []

for ext in extensions:
    image_files.extend(
        glob.glob(
            os.path.join(GT_DIR, ext)
        )
    )

image_files = sorted(image_files)

if len(image_files) == 0:
    raise RuntimeError(
        f"No images found in: {GT_DIR}"
    )

IMAGE_PATH = image_files[0]


# ============================================================
# Load image
# ============================================================

img = Image.open(
    IMAGE_PATH
).convert("RGB")


# ============================================================
# Same deterministic preprocessing
# ============================================================

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        antialias=True
    ),
    transforms.ToTensor()
])

clean = transform(
    img
).unsqueeze(0).to(DEVICE)


# ============================================================
# Create models
# ============================================================

encoder = CleanVQEncoder(
    in_ch=3,
    embed_dim=64
).to(DEVICE)

decoder = CleanVQDecoder(
    embed_dim=64,
    out_ch=3
).to(DEVICE)


# ============================================================
# Load checkpoint
# ============================================================

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE
)

encoder.load_state_dict(
    checkpoint["encoder"]
)

decoder.load_state_dict(
    checkpoint["decoder"]
)

encoder.eval()
decoder.eval()


# ============================================================
# Reconstruction
# ============================================================

with torch.no_grad():

    z, (H, W) = encoder(clean)

    recon = decoder(
        z,
        H,
        W
    )

    loss = F.l1_loss(
        recon,
        clean
    )


# ============================================================
# Print results
# ============================================================

print("=" * 70)
print("ONE-IMAGE CONTINUOUS AUTOENCODER TEST")
print("=" * 70)

print("Device:", DEVICE)
print("Image:", IMAGE_PATH)

print(
    "Input shape:",
    clean.shape
)

print(
    "Latent shape:",
    z.shape
)

print(
    "Reconstruction shape:",
    recon.shape
)

print(
    "Checkpoint update:",
    checkpoint.get("update", "unknown")
)

print(
    "Checkpoint L1:",
    checkpoint.get("loss", "unknown")
)

print(
    "Test L1:",
    loss.item()
)

print("=" * 70)


# ============================================================
# Convert images
# ============================================================

original = clean[0].detach().cpu()

reconstructed = recon[0].detach().cpu()

original = original.permute(
    1, 2, 0
).numpy()

reconstructed = reconstructed.permute(
    1, 2, 0
).numpy()

original = np.clip(
    original,
    0,
    1
)

reconstructed = np.clip(
    reconstructed,
    0,
    1
)


# ============================================================
# Save comparison
# ============================================================

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)

plt.imshow(original)

plt.title("Original GT")

plt.axis("off")


plt.subplot(1, 2, 2)

plt.imshow(reconstructed)

plt.title(
    f"AE Reconstruction\nL1 = {loss.item():.6f}"
)

plt.axis("off")


plt.tight_layout()


output_path = os.path.join(
    OUTPUT_DIR,
    "final_reconstruction.png"
)

plt.savefig(
    output_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()


print(
    "Saved:",
    output_path
)
