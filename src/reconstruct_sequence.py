from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from model import ConvAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequence_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "sequence_reconstruction"
BEST_MODEL_PATH = PROJECT_ROOT / "outputs" / "best_autoencoder.pth"
IMAGE_SIZE = (128, 416)


def get_image_paths(image_dir):
    return sorted(
        list(image_dir.glob("*.png"))
        + list(image_dir.glob("*.jpg"))
        + list(image_dir.glob("*.jpeg"))
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing best model checkpoint: {BEST_MODEL_PATH}. Run src/train.py first."
        )

    image_paths = get_image_paths(SEQUENCE_DIR)
    if len(image_paths) == 0:
        raise RuntimeError(
            f"No sequence images found in {SEQUENCE_DIR}. "
            "Add .png/.jpg/.jpeg images there before running this script."
        )

    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    with torch.no_grad():
        for image_path in tqdm(image_paths, desc="Reconstructing sequence"):
            img = Image.open(image_path).convert("RGB")
            img_tensor = transform(img).unsqueeze(0).to(device)

            z = model.encoder(img_tensor)
            recon = model.decoder(z)

            output_path = OUTPUT_DIR / f"{image_path.stem}_reconstructed.png"
            save_image(recon.squeeze(0).cpu(), output_path)

    print(f"Saved {len(image_paths)} reconstructed sequence images to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
