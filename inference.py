"""
Inference script for detecting positive cells in new images
"""

import torch
import numpy as np
from PIL import Image
import cv2
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

from cell_detection import UNet


def load_model(model_path, device='cuda'):
    """Load trained model"""
    model = UNet(in_channels=3, out_channels=1).to(device)
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"Validation Dice: {checkpoint.get('val_dice', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    return model


def predict_single_image(model, image_path, device='cuda', threshold=0.5, image_size=512):
    """
    Predict cell locations in a single image
    
    Args:
        model: trained U-Net model
        image_path: path to input image
        device: device to run inference on
        threshold: confidence threshold for detection
        image_size: size to resize image for inference
        
    Returns:
        mask: predicted binary mask
        overlay: visualization with detected cells overlaid
        num_cells: number of detected cells
        cell_info: list of dictionaries with cell information
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    image_resized = image.resize((image_size, image_size), Image.BILINEAR)
    
    # Preprocess
    image_np = np.array(image_resized).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        mask = (output.squeeze().cpu().numpy() > threshold).astype(np.uint8)
    
    # Resize mask back to original size
    mask_resized = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
    
    # Create overlay visualization
    image_np_orig = np.array(image)
    overlay = image_np_orig.copy()
    
    # Find contours
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Analyze each cell
    cell_info = []
    for i, contour in enumerate(contours):
        # Calculate properties
        area = cv2.contourArea(contour)
        if area < 10:  # Skip very small detections
            continue
        
        # Calculate centroid
        M = cv2.moments(contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Calculate approximate radius
            radius = int(np.sqrt(area / np.pi))
            
            # Calculate circularity (how round is the object)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            # Store cell info
            cell_info.append({
                'id': i + 1,
                'center': (cx, cy),
                'radius': radius,
                'area': area,
                'circularity': circularity
            })
            
            # Draw on overlay
            # Green circle for cell boundary
            cv2.circle(overlay, (cx, cy), radius, (0, 255, 0), 2)
            # Red dot for center
            cv2.circle(overlay, (cx, cy), 3, (255, 0, 0), -1)
            # Label with ID
            cv2.putText(overlay, str(i + 1), (cx + 5, cy - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Add semi-transparent mask overlay
    mask_color = np.zeros_like(image_np_orig)
    mask_color[mask_resized > 0] = [0, 255, 0]
    overlay = cv2.addWeighted(overlay, 0.8, mask_color, 0.2, 0)
    
    return mask_resized, overlay, len(cell_info), cell_info


def process_batch(model, image_dir, output_dir, device='cuda', threshold=0.5, image_size=512):
    """
    Process a batch of images
    
    Args:
        model: trained model
        image_dir: directory containing images
        output_dir: directory to save results
        device: device to run on
        threshold: detection threshold
        image_size: size for inference
    """
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (output_dir / 'masks').mkdir(exist_ok=True)
    (output_dir / 'overlays').mkdir(exist_ok=True)
    
    # Get all images
    image_files = (list(image_dir.glob('*.png')) + 
                   list(image_dir.glob('*.jpg')) +
                   list(image_dir.glob('*.jpeg')) +
                   list(image_dir.glob('*.tif')) +
                   list(image_dir.glob('*.tiff')))
    
    print(f"Processing {len(image_files)} images...")
    
    # Results summary
    results = []
    
    for img_path in tqdm(image_files, desc="Processing images"):
        try:
            # Predict
            mask, overlay, num_cells, cell_info = predict_single_image(
                model, img_path, device, threshold, image_size
            )
            
            # Save results
            mask_path = output_dir / 'masks' / f"{img_path.stem}_mask.png"
            overlay_path = output_dir / 'overlays' / f"{img_path.stem}_overlay.png"
            
            cv2.imwrite(str(mask_path), mask * 255)
            cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            
            # Save cell info
            results.append({
                'image': img_path.name,
                'num_cells': num_cells,
                'cells': cell_info
            })
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    # Save summary
    with open(output_dir / 'results_summary.txt', 'w') as f:
        f.write("Cell Detection Results\n")
        f.write("=" * 80 + "\n\n")
        
        total_cells = 0
        for result in results:
            f.write(f"Image: {result['image']}\n")
            f.write(f"  Number of cells detected: {result['num_cells']}\n")
            
            if result['cells']:
                f.write("  Cell details:\n")
                for cell in result['cells']:
                    f.write(f"    Cell {cell['id']}: ")
                    f.write(f"Center=({cell['center'][0]}, {cell['center'][1]}), ")
                    f.write(f"Radius={cell['radius']}px, ")
                    f.write(f"Area={cell['area']}px², ")
                    f.write(f"Circularity={cell['circularity']:.3f}\n")
            
            f.write("\n")
            total_cells += result['num_cells']
        
        f.write("=" * 80 + "\n")
        f.write(f"Total images processed: {len(results)}\n")
        f.write(f"Total cells detected: {total_cells}\n")
        f.write(f"Average cells per image: {total_cells / len(results):.2f}\n")
    
    print(f"\nResults saved to: {output_dir}")
    print(f"Total cells detected: {total_cells}")
    print(f"Average cells per image: {total_cells / len(results):.2f}")
    
    return results


def visualize_results(image_path, mask, overlay, cell_info, save_path=None):
    """Create a comprehensive visualization"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    original = Image.open(image_path)
    axes[0].imshow(original)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Mask
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title(f'Detection Mask ({len(cell_info)} cells)')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(overlay)
    axes[2].set_title('Detected Cells')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)
    
    if args.image:
        # Single image inference
        print(f"Processing single image: {args.image}")
        mask, overlay, num_cells, cell_info = predict_single_image(
            model, args.image, device, args.threshold, args.image_size
        )
        
        # Create output directory
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results
        img_name = Path(args.image).stem
        cv2.imwrite(str(output_dir / f"{img_name}_mask.png"), mask * 255)
        cv2.imwrite(str(output_dir / f"{img_name}_overlay.png"),
                   cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        # Create visualization
        visualize_results(args.image, mask, overlay, cell_info,
                         save_path=str(output_dir / f"{img_name}_visualization.png"))
        
        print(f"\n✓ Detected {num_cells} positive cells")
        print(f"Results saved to: {output_dir}")
        
        # Print cell details
        if cell_info and args.verbose:
            print("\nCell details:")
            for cell in cell_info:
                print(f"  Cell {cell['id']}: Center=({cell['center'][0]}, {cell['center'][1]}), "
                      f"Radius={cell['radius']}px, Circularity={cell['circularity']:.3f}")
    
    elif args.image_dir:
        # Batch processing
        print(f"Processing images from directory: {args.image_dir}")
        results = process_batch(
            model, args.image_dir, args.output, device, args.threshold, args.image_size
        )
    
    else:
        print("Error: Please specify either --image or --image-dir")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect positive cells in images")
    
    # Input
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', type=str, help='Path to single image')
    group.add_argument('--image-dir', type=str, help='Path to directory of images')
    
    # Model
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    
    # Parameters
    parser.add_argument('--threshold', type=float, default=0.5, help='Detection threshold (0-1)')
    parser.add_argument('--image-size', type=int, default=512, help='Image size for inference')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    parser.add_argument('--verbose', action='store_true', help='Print detailed information')
    
    args = parser.parse_args()
    
    main(args)
