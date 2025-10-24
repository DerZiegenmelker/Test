# Cell Detection with PyTorch

A deep learning-based system for detecting positive cells (blue, round) in cell cluster images using PyTorch and U-Net architecture.

## Features

- **U-Net Architecture**: State-of-the-art segmentation model for biomedical images
- **Pseudo-Label Generation**: Create training labels automatically using traditional CV methods
- **Data Augmentation**: Comprehensive augmentation pipeline using Albumentations
- **Batch Processing**: Process multiple images efficiently
- **Detailed Analysis**: Get cell counts, sizes, circularity, and locations
- **Visualization**: Generate overlay images showing detected cells

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended, but CPU also works)

### Setup

1. Clone this repository or download the files

2. Install dependencies:
```bash
pip install -r requirements.txt
```

For GPU support, make sure you have CUDA installed and install PyTorch with CUDA support:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Quick Start

### 1. Prepare Your Data

Organize your images in the following structure:
```
data/
├── train/
│   ├── images/
│   │   ├── image1.png
│   │   ├── image2.png
│   │   └── ...
│   └── masks/
│       ├── image1.png
│       ├── image2.png
│       └── ...
└── val/
    ├── images/
    └── masks/
```

### 2. Generate Pseudo-Labels (Optional)

If you don't have ground truth masks, you can generate pseudo-labels using traditional computer vision:

```bash
python create_pseudo_labels.py \
    --input data/train/images \
    --output data/train/masks \
    --visualize
```

Adjust color thresholds if needed:
```bash
python create_pseudo_labels.py \
    --input data/train/images \
    --output data/train/masks \
    --hue-min 90 --hue-max 130 \
    --min-radius 5 --max-radius 50 \
    --min-circularity 0.5
```

### 3. Train the Model

```bash
python train.py \
    --train-images data/train/images \
    --train-masks data/train/masks \
    --val-images data/val/images \
    --val-masks data/val/masks \
    --epochs 50 \
    --batch-size 4 \
    --lr 1e-4
```

Training parameters:
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size (default: 4)
- `--lr`: Learning rate (default: 1e-4)
- `--image-size`: Image size for training (default: 512)
- `--output-model`: Path to save the best model (default: best_cell_detector.pth)

### 4. Run Inference

**Single Image:**
```bash
python inference.py \
    --image path/to/image.png \
    --model best_cell_detector.pth \
    --output results/
```

**Batch Processing:**
```bash
python inference.py \
    --image-dir path/to/images/ \
    --model best_cell_detector.pth \
    --output results/ \
    --threshold 0.5
```

Parameters:
- `--threshold`: Detection confidence threshold 0-1 (default: 0.5)
- `--image-size`: Image size for inference (default: 512)
- `--verbose`: Print detailed cell information

## Output

The inference script generates:

1. **Masks**: Binary segmentation masks (`*_mask.png`)
2. **Overlays**: Visualization with detected cells highlighted (`*_overlay.png`)
3. **Visualization**: Combined view of original, mask, and overlay (`*_visualization.png`)
4. **Summary**: Text file with detailed statistics (`results_summary.txt`)

Each detected cell includes:
- Cell ID
- Center coordinates (x, y)
- Radius
- Area
- Circularity score (0-1, where 1 is a perfect circle)

## Model Architecture

The system uses a U-Net architecture with:
- Encoder-decoder structure with skip connections
- 4 encoder/decoder levels with [64, 128, 256, 512] features
- Batch normalization and ReLU activations
- Sigmoid output for binary segmentation

Loss function: Combined Dice + Binary Cross-Entropy Loss

## Customization

### Adjust Color Detection

The pseudo-label generator uses HSV color space to detect blue cells. Adjust these parameters based on your images:

```python
# In create_pseudo_labels.py
detector = BlueCircleDetector(
    blue_lower_hsv=(90, 50, 50),   # (Hue, Saturation, Value)
    blue_upper_hsv=(130, 255, 255),
    min_radius=5,
    max_radius=50,
    min_circularity=0.5  # 0-1, where 1 is perfect circle
)
```

### Modify Data Augmentation

Edit the augmentation pipeline in `train.py`:

```python
self.transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    # Add more augmentations here
])
```

## Advanced Usage

### Using the Model in Your Code

```python
import torch
from cell_detection import UNet, predict_cells

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels=3, out_channels=1).to(device)
model.load_state_dict(torch.load('best_cell_detector.pth'))

# Predict
mask, overlay, num_cells = predict_cells(model, 'image.png', device=device)
print(f"Detected {num_cells} cells")
```

### Traditional CV Detection Only

If you want to use only the traditional computer vision approach without deep learning:

```python
from create_pseudo_labels import BlueCircleDetector
import numpy as np
from PIL import Image

detector = BlueCircleDetector()
image = np.array(Image.open('image.png'))
mask, circles, _ = detector.detect(image, visualize=True)

print(f"Found {len(circles)} cells")
for i, (x, y, r) in enumerate(circles):
    print(f"Cell {i+1}: center=({x}, {y}), radius={r}")
```

## Tips for Best Results

1. **Data Quality**: Ensure images are well-lit and in focus
2. **Color Consistency**: Try to maintain consistent staining/imaging conditions
3. **Annotation Quality**: If using manual annotations, be consistent
4. **Training Data**: More diverse training data leads to better generalization
5. **Threshold Tuning**: Adjust `--threshold` in inference based on your needs:
   - Lower threshold (0.3-0.4): More detections, may include false positives
   - Higher threshold (0.6-0.7): Fewer false positives, may miss some cells

## Troubleshooting

### CUDA Out of Memory
- Reduce `--batch-size` (try 2 or 1)
- Reduce `--image-size` (try 256 or 384)

### Poor Detection Results
- Check color thresholds in pseudo-label generation
- Increase training epochs
- Collect more training data
- Adjust detection threshold

### Training Too Slow
- Use a GPU if available
- Reduce `--num-workers` if CPU is bottleneck
- Use smaller `--image-size`

## File Structure

```
.
├── cell_detection.py          # Main model and utilities
├── train.py                   # Training script
├── inference.py               # Inference script
├── create_pseudo_labels.py    # Pseudo-label generation
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Citation

If you use U-Net architecture, please cite:
```
Ronneberger, O., Fischer, P., & Brox, T. (2015).
U-Net: Convolutional Networks for Biomedical Image Segmentation.
Medical Image Computing and Computer-Assisted Intervention (MICCAI), 234-241.
```

## License

This code is provided as-is for research and educational purposes.

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review the example commands
3. Ensure all dependencies are correctly installed

## Future Enhancements

Potential improvements:
- Instance segmentation for overlapping cells
- Multi-class detection for different cell types
- Integration with experiment tracking (Weights & Biases, TensorBoard)
- Web interface for easy usage
- Pre-trained models on common cell types
