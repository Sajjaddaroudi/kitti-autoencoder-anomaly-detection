from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import KittiImageDataset
from model import ConvAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "kitti_images"
TEST_DIR = PROJECT_ROOT / "data" / "test_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MAX_EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-3
TRAIN_SPLIT = 0.8
SEED = 42
PATIENCE = 7
MIN_DELTA = 1e-4


def run_eval(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for imgs, _ in loader:
            imgs = imgs.to(device)
            recon = model(imgs)
            loss = criterion(recon, imgs)
            total_loss += loss.item()

    return total_loss / len(loader)


def save_reconstruction_preview(model, loader, device, output_path):
    model.eval()

    with torch.no_grad():
        imgs, _ = next(iter(loader))
        imgs = imgs.to(device)
        sample = imgs[:4]
        recon_sample = model(sample)
        comparison = torch.cat([sample, recon_sample], dim=0)
        save_image(comparison, output_path)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = KittiImageDataset(DATA_DIR)
    if len(dataset) == 0:
        raise RuntimeError(
            f"No images found in {DATA_DIR}. "
            "Add KITTI .png/.jpg images there before training."
        )

    train_size = int(TRAIN_SPLIT * len(dataset))
    val_size = len(dataset) - train_size
    if train_size == 0 or val_size == 0:
        raise RuntimeError(
            "Need at least 2 images in data/kitti_images for an 80/20 train/validation split."
        )

    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = ConvAutoencoder().to(device)
    #criterion = nn.MSELoss()
    criterion = nn.L1Loss()

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    print(
        f"Training on {device} with {len(train_dataset)} train images "
        f"and {len(val_dataset)} validation images."
    )

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        model.train()
        total_loss = 0.0

        for imgs, _ in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{MAX_EPOCHS}"):
            imgs = imgs.to(device)

            recon = model(imgs)
            loss = criterion(recon, imgs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss = run_eval(model, val_loader, criterion, device)

        # Early stopping checks whether validation loss improved enough.
        improved = val_loss < best_val_loss - MIN_DELTA
        if improved:
            best_val_loss = val_loss
            patience_counter = 0

            # Save the best checkpoints whenever validation loss improves.
            torch.save(model.state_dict(), OUTPUT_DIR / "best_autoencoder.pth")
            torch.save(model.encoder.state_dict(), OUTPUT_DIR / "best_encoder.pth")
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch + 1}: train_loss = {train_loss:.6f}, "
            f"val_loss = {val_loss:.6f}, "
            f"patience_counter = {patience_counter}/{PATIENCE}"
        )

        save_reconstruction_preview(
            model, val_loader, device, OUTPUT_DIR / f"val_epoch_{epoch + 1}.png"
        )

        # Stop training if validation loss has not improved for several epochs.
        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch + 1}. Best val_loss = {best_val_loss:.6f}")
            break

    test_dataset = KittiImageDataset(TEST_DIR)
    if len(test_dataset) > 0:
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        test_loss = run_eval(model, test_loader, criterion, device)
        save_reconstruction_preview(
            model, test_loader, device, OUTPUT_DIR / "test_reconstruction.png"
        )
        print(f"Test loss = {test_loss:.6f}")
    else:
        print(f"No test images found in {TEST_DIR}. Skipping test evaluation.")

    torch.save(model.state_dict(), OUTPUT_DIR / "conv_autoencoder_kitti.pth")
    torch.save(model.encoder.state_dict(), OUTPUT_DIR / "encoder_kitti.pth")
    torch.save(model.decoder.state_dict(), OUTPUT_DIR / "decoder_kitti.pth")
    print(f"Saved model, encoder, decoder, and reconstruction samples to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
