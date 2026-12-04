import os
import glob
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from utils.vq_utils import CleanVQEncoder, CleanVQDecoder


# ============================================================
# Configuration
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Your training dataset
GT_DIR = "/home/dr-suresh/AST-main/rain_dataset/train/gt"

# Number of optimizer updates
NUM_UPDATES = 5000

# Save reconstruction every N updates
SAVE_EVERY = 500

# Learning rate
LR = 1e-3

# Fixed image size
IMAGE_SIZE = 256

# Output directory
OUTPUT_DIR = "ae_one_image_results"
CHECKPOINT_DIR = "checkpoints"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# Reproducibility
# ============================================================

SEED = 1234

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ============================================================
# Find one GT image
# ============================================================

extensions = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]

image_files = []

for ext in extensions:
    image_files.extend(
        glob.glob(os.path.join(GT_DIR, ext))
    )

image_files = sorted(image_files)

if len(image_files) == 0:
    raise RuntimeError(
        f"No images found in: {GT_DIR}"
    )

IMAGE_PATH = image_files[0]

print("=" * 70)
print("DETERMINISTIC ONE-IMAGE CONTINUOUS AUTOENCODER")
print("=" * 70)
print("Device:", DEVICE)
print("Image:", IMAGE_PATH)
print("Number of images found:", len(image_files))
print("Updates:", NUM_UPDATES)
print("Learning rate:", LR)
print("=" * 70)


# ============================================================
# Load ONE image
# ============================================================

img = Image.open(IMAGE_PATH).convert("RGB")

print("Original image size:", img.size)


# ------------------------------------------------------------
# Deterministic preprocessing
# ------------------------------------------------------------
#
# No random crop
# No augmentation
#
# If image is not 256x256, resize deterministically.
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        antialias=True
    ),
    transforms.ToTensor()
])

clean = transform(img).unsqueeze(0).to(DEVICE)

print("Input tensor:", clean.shape)
print(
    "Input range:",
    clean.min().item(),
    "to",
    clean.max().item()
)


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
# Optimizer
# ============================================================

optimizer = torch.optim.Adam(
    list(encoder.parameters()) +
    list(decoder.parameters()),
    lr=LR
)


# ============================================================
# Save original image
# ============================================================

with torch.no_grad():

    original = clean[0].detach().cpu()
    original = original.permute(1, 2, 0).numpy()
    original = np.clip(original, 0, 1)

    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 6))
    plt.imshow(original)
    plt.title("Original GT Image")
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "original.png"
        ),
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# Training
# ============================================================

encoder.train()
decoder.train()

best_loss = float("inf")

print("\nStarting training...\n")

for update in range(1, NUM_UPDATES + 1):

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    z, (H, W) = encoder(clean)

    recon = decoder(
        z,
        H,
        W
    )

    # --------------------------------------------------------
    # Reconstruction loss
    # --------------------------------------------------------

    loss = F.l1_loss(
        recon,
        clean
    )

    # --------------------------------------------------------
    # Backpropagation
    # --------------------------------------------------------

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


    # --------------------------------------------------------
    # Track best
    # --------------------------------------------------------

    if loss.item() < best_loss:

        best_loss = loss.item()

        torch.save(
            {
                "update": update,
                "loss": loss.item(),
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
            },
            os.path.join(
                CHECKPOINT_DIR,
                "continuous_ae_one_image_best.pth"
            )
        )


    # --------------------------------------------------------
    # Print progress
    # --------------------------------------------------------

    if update == 1 or update % 100 == 0:

        print(
            f"Update {update:5d}/{NUM_UPDATES} | "
            f"L1: {loss.item():.8f} | "
            f"Best: {best_loss:.8f}"
        )


    # --------------------------------------------------------
    # Save reconstruction periodically
    # --------------------------------------------------------

    if update % SAVE_EVERY == 0:

        with torch.no_grad():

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

            import matplotlib.pyplot as plt

            plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.imshow(original)
            plt.title("Original GT")
            plt.axis("off")

            plt.subplot(1, 2, 2)
            plt.imshow(reconstructed)
            plt.title(
                f"Reconstruction - Update {update}"
            )
            plt.axis("off")

            plt.tight_layout()

            output_path = os.path.join(
                OUTPUT_DIR,
                f"reconstruction_{update:05d}.png"
            )

            plt.savefig(
                output_path,
                dpi=200,
                bbox_inches="tight"
            )

            plt.close()


# ============================================================
# Save final checkpoint
# ============================================================

torch.save(
    {
        "update": NUM_UPDATES,
        "loss": loss.item(),
        "encoder": encoder.state_dict(),
        "decoder": decoder.state_dict(),
    },
    os.path.join(
        CHECKPOINT_DIR,
        "continuous_ae_one_image_final.pth"
    )
)


# ============================================================
# Final output
# ============================================================

print("\n" + "=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print("Final L1:", loss.item())
print("Best L1:", best_loss)

print(
    "Best checkpoint:",
    "checkpoints/continuous_ae_one_image_best.pth"
)

print(
    "Final checkpoint:",
    "checkpoints/continuous_ae_one_image_final.pth"
)

print(
    "Reconstructions:",
    OUTPUT_DIR
)

print("=" * 70)
