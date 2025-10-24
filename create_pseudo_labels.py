"""
Utility script to create pseudo-labels using traditional computer vision methods
Useful when you don't have ground truth annotations
"""

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


class BlueCircleDetector:
    """Detector for blue circular cells using color filtering and morphology"""
    
    def __init__(self, 
                 blue_lower_hsv=(90, 50, 50),
                 blue_upper_hsv=(130, 255, 255),
                 min_radius=5,
                 max_radius=50,
                 min_circularity=0.5):
        """
        Args:
            blue_lower_hsv: Lower HSV bound for blue color
            blue_upper_hsv: Upper HSV bound for blue color
            min_radius: Minimum cell radius in pixels
            max_radius: Maximum cell radius in pixels
            min_circularity: Minimum circularity (0-1, where 1 is perfect circle)
        """
        self.blue_lower = np.array(blue_lower_hsv)
        self.blue_upper = np.array(blue_upper_hsv)
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.min_circularity = min_circularity
    
    def detect(self, image, visualize=False):
        """
        Detect blue circular cells in image
        
        Args:
            image: numpy array (H, W, 3) in RGB format or PIL Image
            visualize: if True, return visualization images
            
        Returns:
            mask: binary mask of detected cells
            circles: list of (x, y, radius) for each detected circle
            vis_images: dict of visualization images (if visualize=True)
        """
        # Convert to numpy if PIL Image
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to BGR for OpenCV
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        
        # Create mask for blue color
        color_mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        
        # Morphological operations to clean up mask
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        
        # Remove noise
        clean_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel_open)
        # Fill holes
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close)
        
        # Find contours
        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by shape and size
        final_mask = np.zeros_like(clean_mask)
        circles = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < np.pi * self.min_radius**2:
                continue
            if area > np.pi * self.max_radius**2:
                continue
            
            # Check circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            if circularity >= self.min_circularity:
                # Calculate centroid
                M = cv2.moments(contour)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    radius = int(np.sqrt(area / np.pi))
                    
                    # Draw on mask
                    cv2.drawContours(final_mask, [contour], -1, 255, -1)
                    circles.append((cx, cy, radius))
        
        vis_images = {}
        if visualize:
            vis_images['color_mask'] = color_mask
            vis_images['clean_mask'] = clean_mask
            vis_images['final_mask'] = final_mask
            
            # Create overlay
            overlay = image.copy()
            for (cx, cy, r) in circles:
                cv2.circle(overlay, (cx, cy), r, (0, 255, 0), 2)
                cv2.circle(overlay, (cx, cy), 2, (255, 0, 0), -1)
            vis_images['overlay'] = overlay
        
        return final_mask, circles, vis_images


def process_images(input_dir, output_dir, detector, save_vis=False):
    """
    Process all images in directory and create pseudo-labels
    
    Args:
        input_dir: directory containing input images
        output_dir: directory to save masks
        detector: BlueCircleDetector instance
        save_vis: if True, save visualization images
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if save_vis:
        vis_path = output_path / 'visualizations'
        vis_path.mkdir(exist_ok=True)
    
    # Get all image files
    image_files = (list(input_path.glob('*.png')) +
                   list(input_path.glob('*.jpg')) +
                   list(input_path.glob('*.jpeg')) +
                   list(input_path.glob('*.tif')) +
                   list(input_path.glob('*.tiff')))
    
    print(f"Processing {len(image_files)} images...")
    
    stats = {
        'total_images': len(image_files),
        'total_cells': 0,
        'cells_per_image': []
    }
    
    for img_path in tqdm(image_files):
        try:
            # Load image
            image = Image.open(img_path).convert('RGB')
            image_np = np.array(image)
            
            # Detect cells
            mask, circles, vis_images = detector.detect(image_np, visualize=save_vis)
            
            # Save mask
            mask_img = Image.fromarray(mask)
            mask_img.save(output_path / img_path.name)
            
            # Save visualizations
            if save_vis and vis_images:
                vis_output = vis_path / img_path.stem
                vis_output.mkdir(exist_ok=True)
                
                for name, img in vis_images.items():
                    save_path = vis_output / f"{name}.png"
                    if img.dtype == bool:
                        img = img.astype(np.uint8) * 255
                    cv2.imwrite(str(save_path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                               if len(img.shape) == 3 else img)
            
            # Update stats
            stats['total_cells'] += len(circles)
            stats['cells_per_image'].append(len(circles))
            
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")
    
    # Print statistics
    print("\n" + "="*60)
    print("Pseudo-label Generation Complete")
    print("="*60)
    print(f"Total images processed: {stats['total_images']}")
    print(f"Total cells detected: {stats['total_cells']}")
    if stats['cells_per_image']:
        print(f"Average cells per image: {np.mean(stats['cells_per_image']):.2f}")
        print(f"Min cells per image: {np.min(stats['cells_per_image'])}")
        print(f"Max cells per image: {np.max(stats['cells_per_image'])}")
    print(f"\nMasks saved to: {output_path}")


def main(args):
    # Create detector with custom parameters
    detector = BlueCircleDetector(
        blue_lower_hsv=(args.hue_min, args.sat_min, args.val_min),
        blue_upper_hsv=(args.hue_max, args.sat_max, args.val_max),
        min_radius=args.min_radius,
        max_radius=args.max_radius,
        min_circularity=args.min_circularity
    )
    
    # Process images
    process_images(args.input, args.output, detector, args.visualize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create pseudo-labels for cell detection using color filtering"
    )
    
    # Input/Output
    parser.add_argument('--input', type=str, required=True,
                       help='Input directory containing images')
    parser.add_argument('--output', type=str, required=True,
                       help='Output directory for masks')
    
    # Color range (HSV)
    parser.add_argument('--hue-min', type=int, default=90,
                       help='Minimum hue value for blue (0-180)')
    parser.add_argument('--hue-max', type=int, default=130,
                       help='Maximum hue value for blue (0-180)')
    parser.add_argument('--sat-min', type=int, default=50,
                       help='Minimum saturation (0-255)')
    parser.add_argument('--sat-max', type=int, default=255,
                       help='Maximum saturation (0-255)')
    parser.add_argument('--val-min', type=int, default=50,
                       help='Minimum value (0-255)')
    parser.add_argument('--val-max', type=int, default=255,
                       help='Maximum value (0-255)')
    
    # Size constraints
    parser.add_argument('--min-radius', type=int, default=5,
                       help='Minimum cell radius in pixels')
    parser.add_argument('--max-radius', type=int, default=50,
                       help='Maximum cell radius in pixels')
    
    # Shape constraints
    parser.add_argument('--min-circularity', type=float, default=0.5,
                       help='Minimum circularity (0-1)')
    
    # Visualization
    parser.add_argument('--visualize', action='store_true',
                       help='Save visualization images')
    
    args = parser.parse_args()
    
    main(args)
