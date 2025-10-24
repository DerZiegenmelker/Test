"""
Example usage demonstrations for the cell detection system
"""

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from cell_detection import UNet, BlueCircleDetector, CellDataset
from create_pseudo_labels import BlueCircleDetector as EnhancedDetector


def example_1_traditional_cv_detection():
    """Example 1: Using traditional CV for detection without deep learning"""
    print("="*60)
    print("Example 1: Traditional CV Detection")
    print("="*60)
    
    # Create detector
    detector = BlueCircleDetector(
        blue_lower=(90, 50, 50),
        blue_upper=(130, 255, 255),
        min_radius=5,
        max_radius=50
    )
    
    # Load an image (replace with your image path)
    # image_path = "your_image.png"
    # image = np.array(Image.open(image_path)) / 255.0
    
    # For demo, create a synthetic image with blue circles
    image = create_synthetic_image()
    
    # Detect cells
    mask, circles = detector.detect(image)
    
    print(f"Detected {len(circles)} cells")
    for i, (x, y, r) in enumerate(circles):
        print(f"  Cell {i+1}: center=({x:3d}, {y:3d}), radius={r:2d}")
    
    return mask, circles


def example_2_create_dataset():
    """Example 2: Creating a dataset for training"""
    print("\n" + "="*60)
    print("Example 2: Creating a Dataset")
    print("="*60)
    
    # Create dataset (replace paths with your data)
    # dataset = CellDataset(
    #     image_dir='data/images',
    #     mask_dir='data/masks',
    #     image_size=(512, 512)
    # )
    
    # print(f"Dataset size: {len(dataset)}")
    # 
    # # Get a sample
    # image, mask, filename = dataset[0]
    # print(f"Image shape: {image.shape}")
    # print(f"Mask shape: {mask.shape}")
    # print(f"Filename: {filename}")
    
    print("Note: Uncomment code and provide data paths to use this example")


def example_3_train_model():
    """Example 3: Training a model"""
    print("\n" + "="*60)
    print("Example 3: Training a Model")
    print("="*60)
    
    print("""
To train a model, use the train.py script:

python train.py \\
    --train-images data/train/images \\
    --train-masks data/train/masks \\
    --val-images data/val/images \\
    --val-masks data/val/masks \\
    --epochs 50 \\
    --batch-size 4 \\
    --lr 1e-4

This will:
1. Load training and validation data
2. Apply data augmentation
3. Train U-Net model
4. Save best model based on validation Dice score
5. Generate training history plots
    """)


def example_4_inference():
    """Example 4: Running inference on new images"""
    print("\n" + "="*60)
    print("Example 4: Inference on New Images")
    print("="*60)
    
    print("""
For single image inference:

python inference.py \\
    --image test_image.png \\
    --model best_cell_detector.pth \\
    --output results/ \\
    --threshold 0.5

For batch processing:

python inference.py \\
    --image-dir test_images/ \\
    --model best_cell_detector.pth \\
    --output results/ \\
    --threshold 0.5 \\
    --verbose
    """)


def example_5_pseudo_labels():
    """Example 5: Generating pseudo-labels"""
    print("\n" + "="*60)
    print("Example 5: Generating Pseudo-Labels")
    print("="*60)
    
    print("""
If you don't have ground truth annotations, generate pseudo-labels:

python create_pseudo_labels.py \\
    --input data/unlabeled_images \\
    --output data/pseudo_masks \\
    --hue-min 90 --hue-max 130 \\
    --min-radius 5 --max-radius 50 \\
    --min-circularity 0.5 \\
    --visualize

Adjust parameters based on your images:
- hue-min/max: Blue color range in HSV (0-180)
- sat-min/max: Saturation range (0-255)
- val-min/max: Value/brightness range (0-255)
- min-radius/max-radius: Cell size range in pixels
- min-circularity: Shape filter (0-1, where 1 is perfect circle)
    """)


def example_6_custom_model_usage():
    """Example 6: Using the model in custom code"""
    print("\n" + "="*60)
    print("Example 6: Custom Model Usage")
    print("="*60)
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(in_channels=3, out_channels=1).to(device)
    
    print(f"Model created on device: {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Example forward pass with dummy data
    dummy_input = torch.randn(1, 3, 512, 512).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")
    
    print("""
To use a trained model:

    # Load model
    model.load_state_dict(torch.load('best_cell_detector.pth'))
    model.eval()
    
    # Prepare image
    image = Image.open('test.png').convert('RGB')
    image_tensor = preprocess_image(image).to(device)
    
    # Predict
    with torch.no_grad():
        mask = model(image_tensor)
        mask = (mask > 0.5).cpu().numpy()
    """)


def example_7_color_threshold_tuning():
    """Example 7: Tuning color detection thresholds"""
    print("\n" + "="*60)
    print("Example 7: Color Threshold Tuning")
    print("="*60)
    
    print("""
To find optimal color thresholds for your images:

1. Convert a sample image to HSV and analyze the blue regions:
   
   import cv2
   image = cv2.imread('sample.png')
   hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
   
   # Sample blue pixels and check their HSV values
   # Adjust detector parameters accordingly

2. Test different threshold ranges:
   
   # More permissive (catches more but may have false positives)
   detector = BlueCircleDetector(
       blue_lower_hsv=(80, 40, 40),
       blue_upper_hsv=(140, 255, 255)
   )
   
   # More strict (fewer false positives but may miss some cells)
   detector = BlueCircleDetector(
       blue_lower_hsv=(100, 60, 60),
       blue_upper_hsv=(120, 255, 255)
   )

3. Test on multiple images and iterate
    """)


def create_synthetic_image():
    """Create a synthetic image with blue circles for demonstration"""
    # Create blank image
    image = np.ones((512, 512, 3), dtype=np.float32)
    
    # Add some blue circles
    import cv2
    circles = [
        (100, 100, 20),
        (250, 150, 15),
        (400, 300, 25),
        (150, 400, 18),
    ]
    
    for (x, y, r) in circles:
        cv2.circle(image, (x, y), r, (0, 0, 1), -1)  # Blue circles
    
    # Add some noise
    noise = np.random.normal(0, 0.05, image.shape)
    image = np.clip(image + noise, 0, 1)
    
    return image


def main():
    """Run all examples"""
    print("\n")
    print("="*60)
    print("Cell Detection System - Example Usage")
    print("="*60)
    print("\nThis script demonstrates various ways to use the cell detection system.")
    print("Uncomment code sections and provide your data paths to run actual examples.\n")
    
    # Run examples
    try:
        example_1_traditional_cv_detection()
    except Exception as e:
        print(f"Example 1 skipped: {e}")
    
    example_2_create_dataset()
    example_3_train_model()
    example_4_inference()
    example_5_pseudo_labels()
    example_6_custom_model_usage()
    example_7_color_threshold_tuning()
    
    print("\n" + "="*60)
    print("Examples Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Prepare your cell images")
    print("2. Generate pseudo-labels or prepare manual annotations")
    print("3. Train the model using train.py")
    print("4. Run inference using inference.py")
    print("\nFor detailed instructions, see README.md")


if __name__ == "__main__":
    main()
