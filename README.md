# KITTI Autoencoder and Frame Anomaly Detection

This project started as a simple convolutional autoencoder for KITTI driving images. The first goal was to train a small encoder-decoder network that can compress a road scene into a latent representation and reconstruct the original frame. After that, I used the trained model for a small anomaly detection experiment on image sequences.

The dataset is not included in this repository. To run the code, download KITTI Raw or KITTI Odometry color images and place them in the folders described below.

## Autoencoder Reconstruction

The autoencoder was trained on KITTI color images resized to `128 x 416`. The model learns to reconstruct road-scene frames from a compressed latent feature map.

Here are a few reconstructed sequence frames produced by `src/reconstruct_sequence.py`. These examples came from `outputs/sequence_reconstruction/`.

| Frame 0 | Frame 12 |
|---|---|
| ![sequence reconstruction frame 0](docs/results/sequence_reconstruction_0000000000.png) | ![sequence reconstruction frame 12](docs/results/sequence_reconstruction_0000000012.png) |

| Frame 19 | Frame 20 |
|---|---|
| ![sequence reconstruction frame 19](docs/results/sequence_reconstruction_0000000019.png) | ![sequence reconstruction frame 20](docs/results/sequence_reconstruction_0000000020.png) |

## Anomaly Detection Test

After training the autoencoder, I tested whether it could detect corrupted frames in a driving sequence. The script corrupts selected frames in memory only. It does not overwrite or modify the original KITTI images.

The detector uses reconstruction error:

1. Read the sequence in filename order.
2. Corrupt a few random frames after the warmup period.
3. Reconstruct every frame with the trained autoencoder.
4. Compare each frame with its reconstruction.
5. Use a rolling baseline from previous normal frames to decide whether the current frame is anomalous.

This is closer to a real-time setup because the detector only uses earlier frames to build the normal baseline.

Example corruption test:

| Clean frame | Corrupted in memory |
|---|---|
| ![clean corrupted-test frame](docs/results/frame_000012_original_clean_frame.png) | ![corrupted frame](docs/results/frame_000012_corrupted_in_memory_frame.png) |

| Reconstructed corrupted frame | Reconstruction error heatmap |
|---|---|
| ![reconstructed corrupted frame](docs/results/frame_000012_reconstructed_corrupted_frame.png) | ![reconstruction error heatmap](docs/results/frame_000012_absolute_reconstruction_error_heatmap.png) |

The plot below shows reconstruction error over the sequence. The dashed line is the rolling threshold, and red points are frames marked as anomalous.

![corruption test anomaly plot](docs/results/corruption_test_change_scores.png)

## Model Details

Model: `ConvAutoencoder`

Input image size:

```text
3 x 128 x 416
```

Encoder:

```text
Conv2d(3 -> 32), kernel=4, stride=2, padding=1
BatchNorm2d(32)
ReLU
Conv2d(32 -> 64), kernel=4, stride=2, padding=1
BatchNorm2d(64)
ReLU
Conv2d(64 -> 256), kernel=4, stride=2, padding=1
ReLU
```

Decoder:

```text
ConvTranspose2d(256 -> 64), kernel=4, stride=2, padding=1
ReLU
ConvTranspose2d(64 -> 32), kernel=4, stride=2, padding=1
ReLU
ConvTranspose2d(32 -> 3), kernel=4, stride=2, padding=1
Sigmoid
```

Parameter count:

```text
Total parameters:   593,539
Encoder parameters: 296,992
Decoder parameters: 296,547
```

Training run used:

```text
Training images: 447
Train/validation split: 80/20
Loss: L1Loss
Optimizer: Adam
Learning rate: 1e-3
Batch size: 16
Max epochs: 100
Early stopping patience: 7
Early stopping min_delta: 1e-4
```

## Project Structure

```text
kitti_autoencoder/
  data/
    kitti_images/
    test_images/
    sequence_images/
  docs/
    results/
  src/
    dataset.py
    model.py
    train.py
    reconstruct_sequence.py
    sequence_anomaly_detector.py
  outputs/
  README.md
  requirements.txt
```

## Data

The data folders are intentionally empty in the repository. KITTI images should be added locally.

Training images:

```text
data/kitti_images/
```

Optional held-out test images:

```text
data/test_images/
```

Sequence images for reconstruction and anomaly detection:

```text
data/sequence_images/
```

The scripts support:

```text
.png
.jpg
.jpeg
```

## Install

From the project folder:

```powershell
pip install -r requirements.txt
```

If using Anaconda on Windows, run with the Anaconda Python executable:

```powershell
C:\Users\sajja\anaconda3\python.exe src\train.py
```

## Train

Put KITTI training images into:

```text
data/kitti_images/
```

Then run:

```powershell
python src/train.py
```

The training script saves:

```text
outputs/best_autoencoder.pth
outputs/best_encoder.pth
outputs/conv_autoencoder_kitti.pth
outputs/encoder_kitti.pth
outputs/decoder_kitti.pth
```

The best checkpoints are saved when validation loss improves.

## Reconstruct a Sequence

Put sequence frames into:

```text
data/sequence_images/
```

Then run:

```powershell
python src/reconstruct_sequence.py
```

Reconstructed frames are written to:

```text
outputs/sequence_reconstruction/
```

## Run Anomaly Detection

The anomaly detector uses `outputs/best_autoencoder.pth`, so train the model first.

Then run:

```powershell
python src/sequence_anomaly_detector.py
```

It saves:

```text
outputs/corruption_test_scores.csv
outputs/corruption_test_change_scores.png
outputs/corruption_test_visuals/
```

The detector currently corrupts about one frame per ten eligible frames after the warmup/ignore period. The corruption is only done in memory, so the original sequence images stay unchanged.

## Notes

- The repository does not include KITTI data.
- The repository does not need to include trained checkpoints unless you want to share a specific run.
- Use CUDA if available; otherwise the scripts run on CPU.
- If memory is limited, reduce `BATCH_SIZE` in `src/train.py`.
