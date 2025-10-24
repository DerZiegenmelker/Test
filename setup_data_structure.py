"""
Helper script to create the recommended data directory structure
"""

import os
from pathlib import Path
import argparse


def create_directory_structure(base_dir='data'):
    """
    Create the recommended directory structure for training
    
    Structure:
    data/
    ├── train/
    │   ├── images/
    │   └── masks/
    ├── val/
    │   ├── images/
    │   └── masks/
    └── test/
        └── images/
    """
    base_path = Path(base_dir)
    
    directories = [
        base_path / 'train' / 'images',
        base_path / 'train' / 'masks',
        base_path / 'val' / 'images',
        base_path / 'val' / 'masks',
        base_path / 'test' / 'images',
    ]
    
    print("Creating directory structure...")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"✓ Created: {directory}")
    
    # Create a README in the data directory
    readme_content = """# Data Directory

Place your images in the following directories:

## Training Data
- `train/images/`: Training images
- `train/masks/`: Corresponding segmentation masks (binary images where white=cell, black=background)

## Validation Data
- `val/images/`: Validation images
- `val/masks/`: Corresponding segmentation masks

## Test Data
- `test/images/`: Test images for inference

## Masks Format
Masks should be binary images (PNG format recommended):
- White pixels (255): Positive cells
- Black pixels (0): Background

If you don't have masks, you can generate pseudo-labels using:
```bash
python create_pseudo_labels.py \\
    --input train/images \\
    --output train/masks \\
    --visualize
```

## Data Split Recommendation
- Training: 70-80% of your data
- Validation: 10-15% of your data
- Test: 10-15% of your data

Make sure images in train/val/test do not overlap!
"""
    
    with open(base_path / 'README.md', 'w') as f:
        f.write(readme_content)
    
    print(f"\n✓ Created data directory structure at: {base_path.absolute()}")
    print("\nNext steps:")
    print("1. Place your images in the appropriate directories")
    print("2. Either provide masks or generate pseudo-labels")
    print("3. Run training: python train.py --train-images data/train/images --train-masks data/train/masks ...")


def split_data(source_dir, train_ratio=0.7, val_ratio=0.15, output_dir='data'):
    """
    Split images into train/val/test sets
    
    Args:
        source_dir: Directory containing all images
        train_ratio: Fraction for training (default: 0.7)
        val_ratio: Fraction for validation (default: 0.15)
        output_dir: Base output directory (default: 'data')
    """
    import shutil
    import random
    
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Get all images
    image_files = (list(source_path.glob('*.png')) +
                   list(source_path.glob('*.jpg')) +
                   list(source_path.glob('*.jpeg')) +
                   list(source_path.glob('*.tif')) +
                   list(source_path.glob('*.tiff')))
    
    if not image_files:
        print(f"No images found in {source_dir}")
        return
    
    # Shuffle
    random.shuffle(image_files)
    
    # Calculate splits
    n_total = len(image_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_files = image_files[:n_train]
    val_files = image_files[n_train:n_train + n_val]
    test_files = image_files[n_train + n_val:]
    
    print(f"Splitting {n_total} images:")
    print(f"  Training: {len(train_files)} images ({len(train_files)/n_total*100:.1f}%)")
    print(f"  Validation: {len(val_files)} images ({len(val_files)/n_total*100:.1f}%)")
    print(f"  Test: {len(test_files)} images ({len(test_files)/n_total*100:.1f}%)")
    
    # Create directories
    create_directory_structure(output_dir)
    
    # Copy files
    def copy_files(files, split_name):
        dest_dir = output_path / split_name / 'images'
        for f in files:
            shutil.copy2(f, dest_dir / f.name)
        print(f"✓ Copied {len(files)} files to {dest_dir}")
    
    copy_files(train_files, 'train')
    copy_files(val_files, 'val')
    copy_files(test_files, 'test')
    
    print("\n✓ Data split complete!")


def main():
    parser = argparse.ArgumentParser(description="Setup data directory structure")
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Create structure command
    create_parser = subparsers.add_parser('create', help='Create directory structure')
    create_parser.add_argument('--output', type=str, default='data',
                              help='Base directory for data structure (default: data)')
    
    # Split data command
    split_parser = subparsers.add_parser('split', help='Split images into train/val/test')
    split_parser.add_argument('--source', type=str, required=True,
                             help='Directory containing all images')
    split_parser.add_argument('--output', type=str, default='data',
                             help='Base output directory (default: data)')
    split_parser.add_argument('--train-ratio', type=float, default=0.7,
                             help='Fraction for training (default: 0.7)')
    split_parser.add_argument('--val-ratio', type=float, default=0.15,
                             help='Fraction for validation (default: 0.15)')
    
    args = parser.parse_args()
    
    if args.command == 'create':
        create_directory_structure(args.output)
    elif args.command == 'split':
        split_data(args.source, args.train_ratio, args.val_ratio, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
