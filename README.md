### Positive Cell Detector (blue, mostly round)

This repository contains a simple PyTorch UNet model and a classical image-processing fallback to detect positive cells that are blue and mostly round in cluster images.

#### Installation

```bash
pip install -r requirements.txt
```

If you have a GPU with CUDA, install the matching PyTorch build (see `https://pytorch.org/get-started/locally/`).

#### Data layout

- `images/`: training images (`.png/.jpg/.tif`)
- `masks/`: binary masks with white (255) where the positive blue cells are, same filenames as in `images/`.

Example:

```
images/
  img_001.png
  img_002.png
masks/
  img_001.png
  img_002.png
```

#### Train UNet

```bash
python positive_cell_detector.py train \
  --images_dir images \
  --masks_dir masks \
  --epochs 30 \
  --batch_size 4 \
  --lr 1e-3 \
  --checkpoint_dir runs/positive_cell_detector
```

This will write the best checkpoint to `runs/positive_cell_detector/best_model.pt`.

#### Inference with model

```bash
python positive_cell_detector.py infer \
  --images_dir path/to/test_images \
  --checkpoint runs/positive_cell_detector/best_model.pt \
  --output_dir outputs
```

Outputs:
- `outputs/masks/…`: predicted binary masks (PNG)
- `outputs/overlays/…`: overlays with bounding boxes and centers
- `outputs/results.csv`: per-image counts

If no checkpoint is provided, the script will fall back to the classical blue-round detection.

#### Classical blue-round detection only

```bash
python positive_cell_detector.py classical \
  --images_dir path/to/test_images \
  --output_dir outputs \
  --hsv_low 90,30,30 \
  --hsv_high 140,255,255 \
  --min_area 30 \
  --circularity 0.4
```

Tune `--hsv_low/--hsv_high` if your staining differs; they are HSV ranges for blue.

#### Notes

- UNet expects RGB inputs; OpenCV loads BGR and is converted internally.
- Training masks should be single-channel binary where foreground=255.
- Post-processing filters by connected-component area and circularity to count mostly-round positives.
