import csv
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.utils import save_image
from tqdm import tqdm

from model import ConvAutoencoder


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequence_images"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
VISUALS_DIR = OUTPUT_DIR / "corruption_test_visuals"
CHECKPOINT_PATH = OUTPUT_DIR / "best_autoencoder.pth"
CSV_PATH = OUTPUT_DIR / "corruption_test_scores.csv"
PLOT_PATH = OUTPUT_DIR / "corruption_test_change_scores.png"

IMAGE_SIZE = (128, 416)
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}

# Set to None so the script chooses random frames after the warmup/ignore period.
CORRUPT_FRAME_INDEX = None
CORRUPTIONS_PER_ELIGIBLE_FRAMES = 10

# Real-time detector settings.
WARMUP_FRAMES = 8
ROLLING_WINDOW = 12
MAD_SCALE = 6.0
MIN_ABSOLUTE_THRESHOLD = 0.025
IGNORE_FRAMES_AFTER_WARMUP = 3
DETECTION_START_FRAME = WARMUP_FRAMES + IGNORE_FRAMES_AFTER_WARMUP


def get_image_paths(image_dir):
    """Read image paths in sorted filename order from first frame to last frame."""
    if not image_dir.exists():
        raise FileNotFoundError(f"Missing image folder: {image_dir}")

    # Ignore hidden placeholder files such as .gitkeep.
    all_files = sorted(
        [
            path
            for path in image_dir.iterdir()
            if path.is_file() and not path.name.startswith(".")
        ]
    )
    image_paths = [
        path for path in all_files if path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    unsupported_files = [
        path for path in all_files if path.suffix.lower() not in SUPPORTED_EXTENSIONS
    ]

    if unsupported_files:
        names = ", ".join(path.name for path in unsupported_files[:10])
        raise RuntimeError(
            "Unsupported files found in the sequence folder. "
            f"Supported extensions are: {sorted(SUPPORTED_EXTENSIONS)}. "
            f"Unsupported examples: {names}"
        )

    if len(image_paths) == 0:
        raise RuntimeError(f"No supported images found in {image_dir}")

    return image_paths


def load_model(device):
    """Load the trained autoencoder. This script does not retrain the model."""
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint file: {CHECKPOINT_PATH}. "
            "Run src/train.py first so outputs/best_autoencoder.pth is created."
        )

    model = ConvAutoencoder().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()
    return model


def corrupt_image_in_memory(image):
    """Create a corrupted copy of one image without changing the original file."""
    corrupted = image.copy()

    # Strong blur makes the corrupted frame visually different.
    corrupted = corrupted.filter(ImageFilter.GaussianBlur(radius=5))

    # Black rectangle simulates sensor dropout or an occlusion.
    width, height = corrupted.size
    patch_left = int(width * 0.25)
    patch_top = int(height * 0.20)
    patch_right = int(width * 0.80)
    patch_bottom = int(height * 0.75)

    pixels = corrupted.load()
    for y in range(patch_top, patch_bottom):
        for x in range(patch_left, patch_right):
            pixels[x, y] = (0, 0, 0)

    return corrupted


def add_gaussian_noise(tensor, std=0.25):
    """Add Gaussian noise to a tensor and keep pixel values in [0, 1]."""
    noise = torch.randn_like(tensor) * std
    return torch.clamp(tensor + noise, 0.0, 1.0)


def choose_corrupt_frame_indices(image_count):
    """Choose about one random corruption test frame per 10 eligible frames."""
    if image_count <= DETECTION_START_FRAME:
        raise RuntimeError(
            f"Need more than {DETECTION_START_FRAME} images when "
            "CORRUPT_FRAME_INDEX is None."
        )
    eligible_indices = list(range(DETECTION_START_FRAME, image_count))
    corrupt_count = max(1, len(eligible_indices) // CORRUPTIONS_PER_ELIGIBLE_FRAMES)
    return sorted(random.sample(eligible_indices, corrupt_count))


def load_sequence_tensors(image_paths, transform, corrupt_frame_indices):
    """Load all frames and corrupt only the selected frames in memory."""
    corrupt_frame_set = set(corrupt_frame_indices)
    visual_frames = {}
    sequence_tensors = []

    for index, image_path in enumerate(tqdm(image_paths, desc="Loading sequence")):
        image = Image.open(image_path).convert("RGB")

        if index in corrupt_frame_set:
            clean_frame = image.copy()
            image = corrupt_image_in_memory(image)
            corrupted_frame = image.copy()
            visual_frames[index] = {
                "clean_frame": clean_frame,
                "corrupted_frame": corrupted_frame,
            }

        image_tensor = transform(image)

        if index in corrupt_frame_set:
            image_tensor = add_gaussian_noise(image_tensor)

        sequence_tensors.append(image_tensor)

    return sequence_tensors, visual_frames


def reconstruction_error(model, image_tensor, device):
    """Return the mean absolute reconstruction error for one image tensor."""
    with torch.no_grad():
        input_tensor = image_tensor.unsqueeze(0).to(device)
        reconstruction = model(input_tensor).squeeze(0).cpu()
        error = torch.abs(image_tensor - reconstruction).mean().item()

    return error


def robust_threshold(previous_scores):
    """Use median and MAD so one weird older frame does not ruin the threshold."""
    scores = torch.tensor(previous_scores, dtype=torch.float32)
    median = scores.median().item()
    mad = torch.abs(scores - median).median().item()

    # 1.4826 makes MAD behave more like standard deviation for normal data.
    threshold = median + MAD_SCALE * 1.4826 * mad
    return max(threshold, MIN_ABSOLUTE_THRESHOLD), median, mad


def compute_realtime_scores(model, sequence_tensors, image_paths, corrupt_frame_indices, device):
    """Score each frame using only reconstruction error and earlier frames."""
    rows = []
    previous_scores = []
    corrupt_frame_set = set(corrupt_frame_indices)

    for frame_index, image_tensor in enumerate(
        tqdm(sequence_tensors, desc="Scoring frames")
    ):
        score = reconstruction_error(model, image_tensor, device)

        if frame_index < DETECTION_START_FRAME:
            threshold = None
            baseline_median = None
            baseline_mad = None
            is_anomalous = False
        else:
            window_scores = previous_scores[-ROLLING_WINDOW:]
            threshold, baseline_median, baseline_mad = robust_threshold(window_scores)
            is_anomalous = score > threshold

        rows.append(
            {
                "frame_index": frame_index,
                "filename": image_paths[frame_index].name,
                "reconstruction_error": score,
                "threshold": threshold,
                "baseline_median": baseline_median,
                "baseline_mad": baseline_mad,
                "is_corrupted_test_frame": frame_index in corrupt_frame_set,
                "is_anomalous": is_anomalous,
            }
        )

        # In real time, only non-anomalous frames update the normal baseline.
        if not is_anomalous:
            previous_scores.append(score)

    return rows


def corrupted_frame_results(rows, corrupt_frame_indices):
    """Return detection status for every frame corrupted by this test."""
    return {
        frame_index: rows[frame_index]["is_anomalous"]
        for frame_index in corrupt_frame_indices
    }


def save_scores_csv(rows):
    """Save frame-level real-time anomaly scores to a CSV file."""
    with CSV_PATH.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "frame_index",
                "filename",
                "reconstruction_error",
                "threshold",
                "baseline_median",
                "baseline_mad",
                "is_corrupted_test_frame",
                "is_anomalous",
            ]
        )

        for row in rows:
            writer.writerow(
                [
                    row["frame_index"],
                    row["filename"],
                    f"{row['reconstruction_error']:.6f}",
                    "" if row["threshold"] is None else f"{row['threshold']:.6f}",
                    ""
                    if row["baseline_median"] is None
                    else f"{row['baseline_median']:.6f}",
                    "" if row["baseline_mad"] is None else f"{row['baseline_mad']:.6f}",
                    row["is_corrupted_test_frame"],
                    row["is_anomalous"],
                ]
            )


def save_score_plot(rows, corrupt_frame_indices):
    """Save a frame-level plot with reconstruction error and dynamic threshold."""
    frame_indices = [row["frame_index"] for row in rows]
    scores = [row["reconstruction_error"] for row in rows]
    thresholds = [row["threshold"] for row in rows]
    anomaly_x = [row["frame_index"] for row in rows if row["is_anomalous"]]
    anomaly_y = [row["reconstruction_error"] for row in rows if row["is_anomalous"]]

    plt.figure(figsize=(12, 5))
    plt.plot(frame_indices, scores, label="Reconstruction error", linewidth=1.5)
    plt.plot(frame_indices, thresholds, label="Rolling threshold", linestyle="--")
    for list_index, corrupt_frame_index in enumerate(corrupt_frame_indices):
        label = "Corrupted test frames" if list_index == 0 else None
        plt.axvline(
            corrupt_frame_index,
            color="purple",
            linestyle=":",
            label=label,
        )
    plt.scatter(anomaly_x, anomaly_y, color="red", label="Anomalous frames")
    plt.xlabel("Frame index")
    plt.ylabel("Score")
    plt.title("Real-Time Reconstruction Error Anomaly Detection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()


def save_visuals(model, visual_frames, transform, device):
    """Save clean, corrupted, reconstructed, and error heatmap images."""
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    for old_file in VISUALS_DIR.glob("*.png"):
        old_file.unlink()

    for frame_index, frames in visual_frames.items():
        clean_tensor = transform(frames["clean_frame"])
        corrupted_tensor = transform(frames["corrupted_frame"])
        corrupted_tensor = add_gaussian_noise(corrupted_tensor)

        with torch.no_grad():
            input_tensor = corrupted_tensor.unsqueeze(0).to(device)
            reconstruction = model(input_tensor).squeeze(0).cpu()

        error = torch.abs(corrupted_tensor - reconstruction)
        heatmap = error.mean(dim=0)
        heatmap = heatmap / heatmap.max().clamp(min=1e-8)

        prefix = f"frame_{frame_index:06d}"
        save_image(clean_tensor, VISUALS_DIR / f"{prefix}_original_clean_frame.png")
        save_image(corrupted_tensor, VISUALS_DIR / f"{prefix}_corrupted_in_memory_frame.png")
        save_image(reconstruction, VISUALS_DIR / f"{prefix}_reconstructed_corrupted_frame.png")
        save_image(heatmap, VISUALS_DIR / f"{prefix}_absolute_reconstruction_error_heatmap.png")


def print_report(rows, image_paths, corrupt_frame_indices, detection_results):
    """Print a clear summary and frame-by-frame real-time scores."""
    highest_score = max(row["reconstruction_error"] for row in rows)
    first_filename = image_paths[0].name
    last_filename = image_paths[-1].name
    detected_count = sum(detection_results.values())

    print("\nCorruption Test Report")
    print("======================")
    print(f"First sequence frame: index=0, filename={first_filename}")
    print(f"Last sequence frame: index={len(image_paths) - 1}, filename={last_filename}")
    print(f"Corrupted frame indices: {corrupt_frame_indices}")
    print(
        f"Detected corrupted frames: {detected_count}/{len(corrupt_frame_indices)}"
    )
    print(f"Warmup frames: {WARMUP_FRAMES}")
    print(f"Ignored frames after warmup: {IGNORE_FRAMES_AFTER_WARMUP}")
    print(f"Rolling window: {ROLLING_WINDOW}")
    print(f"Detection starts at frame: {DETECTION_START_FRAME}")
    print(f"Highest reconstruction error: {highest_score:.6f}")
    print("Per-corrupted-frame detection:")
    for frame_index in corrupt_frame_indices:
        print(
            f"  frame={frame_index} | filename={image_paths[frame_index].name} | "
            f"detected={detection_results[frame_index]}"
        )
    print("\nFrame-by-frame real-time scores:")

    for row in rows:
        threshold_text = (
            "warmup" if row["threshold"] is None else f"{row['threshold']:.6f}"
        )
        print(
            f"frame={row['frame_index']} | "
            f"filename={row['filename']} | "
            f"reconstruction_error={row['reconstruction_error']:.6f} | "
            f"threshold={threshold_text} | "
            f"corrupted_test_frame={row['is_corrupted_test_frame']} | "
            f"anomalous={row['is_anomalous']}"
        )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = get_image_paths(SEQUENCE_DIR)
    if len(image_paths) < 2:
        raise RuntimeError("Need at least 2 sequence images to compare frames.")

    if CORRUPT_FRAME_INDEX is None:
        corrupt_frame_indices = choose_corrupt_frame_indices(len(image_paths))
    else:
        corrupt_frame_indices = [CORRUPT_FRAME_INDEX]

    for corrupt_frame_index in corrupt_frame_indices:
        if corrupt_frame_index < 0 or corrupt_frame_index >= len(image_paths):
            raise IndexError(
                f"CORRUPT_FRAME_INDEX={corrupt_frame_index} is outside the valid range "
                f"0 to {len(image_paths) - 1}."
            )
        if corrupt_frame_index < DETECTION_START_FRAME:
            raise ValueError(
                f"CORRUPT_FRAME_INDEX must be at least {DETECTION_START_FRAME} for this "
                "real-time detector, because earlier frames build a stable normal baseline."
            )

    transform = transforms.Compose(
        [
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
        ]
    )

    print(f"Using device: {device}")
    print(f"Found {len(image_paths)} images in {SEQUENCE_DIR}")
    print(f"Randomly corrupting frames: {corrupt_frame_indices}")
    print("No original image files will be modified.")

    model = load_model(device)
    sequence_tensors, visual_frames = load_sequence_tensors(
        image_paths, transform, corrupt_frame_indices
    )
    rows = compute_realtime_scores(
        model, sequence_tensors, image_paths, corrupt_frame_indices, device
    )
    detection_results = corrupted_frame_results(rows, corrupt_frame_indices)

    print_report(rows, image_paths, corrupt_frame_indices, detection_results)
    save_scores_csv(rows)
    save_score_plot(rows, corrupt_frame_indices)
    save_visuals(model, visual_frames, transform, device)

    print(f"\nSaved CSV to {CSV_PATH}")
    print(f"Saved plot to {PLOT_PATH}")
    print(f"Saved visuals to {VISUALS_DIR}")


if __name__ == "__main__":
    main()
