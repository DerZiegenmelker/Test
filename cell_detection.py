"""
Cell Detection Model using PyTorch
Detects positive cells (blue, round) in cell cluster images using U-Net architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import cv2
import os
from pathlib import Path


class DoubleConv(nn.Module):
    """Double Convolution block for U-Net"""
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """U-Net architecture for cell segmentation"""
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Encoder
        for feature in features:
            self.encoder.append(DoubleConv(in_channels, feature))
            in_channels = feature
        
        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        
        # Decoder
        for feature in reversed(features):
            self.decoder.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            self.decoder.append(DoubleConv(feature * 2, feature))
        
        # Final convolution
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)
    
    def forward(self, x):
        skip_connections = []
        
        # Encoder
        for encode in self.encoder:
            x = encode(x)
            skip_connections.append(x)
            x = self.pool(x)
        
        # Bottleneck
        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]
        
        # Decoder
        for idx in range(0, len(self.decoder), 2):
            x = self.decoder[idx](x)
            skip_connection = skip_connections[idx // 2]
            
            # Handle size mismatch
            if x.shape != skip_connection.shape:
                x = F.interpolate(x, size=skip_connection.shape[2:])
            
            concat_skip = torch.cat((skip_connection, x), dim=1)
            x = self.decoder[idx + 1](concat_skip)
        
        return torch.sigmoid(self.final_conv(x))


class CellDataset(Dataset):
    """Dataset for cell cluster images"""
    def __init__(self, image_dir, mask_dir=None, transform=None, image_size=(512, 512)):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.transform = transform
        self.image_size = image_size
        
        # Get all image files
        self.images = sorted([f for f in self.image_dir.glob('*.png')] + 
                           [f for f in self.image_dir.glob('*.jpg')] +
                           [f for f in self.image_dir.glob('*.tif')] +
                           [f for f in self.image_dir.glob('*.tiff')])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Resize
        image = image.resize(self.image_size, Image.BILINEAR)
        
        # Load mask if available
        if self.mask_dir:
            mask_path = self.mask_dir / img_path.name
            if mask_path.exists():
                mask = Image.open(mask_path).convert('L')
                mask = mask.resize(self.image_size, Image.NEAREST)
                mask = np.array(mask) / 255.0
            else:
                mask = np.zeros(self.image_size)
        else:
            mask = np.zeros(self.image_size)
        
        # Convert to tensor
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0).float()
        
        if self.transform:
            image = self.transform(image)
        
        return image, mask, str(img_path.name)


class BlueCircleDetector:
    """Detector for blue circular cells using color filtering and Hough Circle Transform"""
    
    def __init__(self, 
                 blue_lower=(90, 50, 50),    # HSV lower bound for blue
                 blue_upper=(130, 255, 255),  # HSV upper bound for blue
                 min_radius=5,
                 max_radius=50):
        self.blue_lower = np.array(blue_lower)
        self.blue_upper = np.array(blue_upper)
        self.min_radius = min_radius
        self.max_radius = max_radius
    
    def detect(self, image):
        """
        Detect blue circular cells in image
        
        Args:
            image: numpy array (H, W, 3) in RGB format
            
        Returns:
            mask: binary mask of detected cells
            circles: list of (x, y, radius) for each detected circle
        """
        # Convert to BGR for OpenCV
        if isinstance(image, torch.Tensor):
            image = image.permute(1, 2, 0).cpu().numpy()
        
        image_bgr = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # Convert to HSV
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        
        # Create mask for blue color
        mask = cv2.inRange(hsv, self.blue_lower, self.blue_upper)
        
        # Morphological operations to clean up mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Detect circles using Hough Transform
        circles = cv2.HoughCircles(
            mask,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=self.min_radius * 2,
            param1=50,
            param2=15,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )
        
        # Create refined mask with detected circles
        refined_mask = np.zeros_like(mask)
        circle_list = []
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype(int)
            for (x, y, r) in circles:
                cv2.circle(refined_mask, (x, y), r, 255, -1)
                circle_list.append((x, y, r))
        
        return refined_mask / 255.0, circle_list


def create_pseudo_labels(image_dir, output_dir, detector=None):
    """
    Create pseudo-labels for unlabeled data using traditional CV methods
    
    Args:
        image_dir: directory containing images
        output_dir: directory to save generated masks
        detector: BlueCircleDetector instance (optional)
    """
    if detector is None:
        detector = BlueCircleDetector()
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    image_files = list(Path(image_dir).glob('*.png')) + \
                  list(Path(image_dir).glob('*.jpg')) + \
                  list(Path(image_dir).glob('*.tif')) + \
                  list(Path(image_dir).glob('*.tiff'))
    
    print(f"Creating pseudo-labels for {len(image_files)} images...")
    
    for img_path in image_files:
        image = Image.open(img_path).convert('RGB')
        image_np = np.array(image) / 255.0
        
        mask, circles = detector.detect(image_np)
        
        # Save mask
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        mask_img.save(output_path / img_path.name)
        
        print(f"Processed {img_path.name}: Found {len(circles)} cells")


def train_model(model, train_loader, val_loader, num_epochs=50, device='cuda', lr=1e-4):
    """Train the cell detection model"""
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()
    
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        for images, masks, _ in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for images, masks, _ in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'best_cell_detector.pth')
            print(f"Model saved with val_loss: {val_loss:.4f}")
    
    return model


def predict_cells(model, image_path, device='cuda', threshold=0.5):
    """
    Predict cell locations in a new image
    
    Args:
        model: trained U-Net model
        image_path: path to input image
        device: device to run inference on
        threshold: confidence threshold for detection
        
    Returns:
        mask: predicted binary mask
        overlay: visualization with detected cells overlaid
    """
    model.eval()
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    original_size = image.size
    image = image.resize((512, 512), Image.BILINEAR)
    
    # Preprocess
    image_np = np.array(image).astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(image_tensor)
        mask = (output.squeeze().cpu().numpy() > threshold).astype(np.uint8)
    
    # Resize mask back to original size
    mask_resized = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
    
    # Create overlay visualization
    image_np_orig = np.array(Image.open(image_path).convert('RGB'))
    overlay = image_np_orig.copy()
    overlay[mask_resized > 0] = overlay[mask_resized > 0] * 0.5 + np.array([0, 255, 0]) * 0.5
    
    # Find contours and count cells
    contours, _ = cv2.findContours(mask_resized, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw circles around detected cells
    for contour in contours:
        # Calculate centroid
        M = cv2.moments(contour)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # Calculate approximate radius
            area = cv2.contourArea(contour)
            radius = int(np.sqrt(area / np.pi))
            
            # Draw circle
            cv2.circle(overlay, (cx, cy), radius, (0, 255, 0), 2)
            cv2.circle(overlay, (cx, cy), 2, (255, 0, 0), -1)
    
    print(f"Detected {len(contours)} positive cells")
    
    return mask_resized, overlay, len(contours)


def main():
    """Example usage"""
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    model = UNet(in_channels=3, out_channels=1).to(device)
    print("Model created")
    
    # Example: Create pseudo-labels if you don't have ground truth
    # Uncomment if you have unlabeled images
    # create_pseudo_labels('data/images', 'data/masks')
    
    # Example: Training
    # Uncomment when you have data ready
    """
    train_dataset = CellDataset('data/train/images', 'data/train/masks')
    val_dataset = CellDataset('data/val/images', 'data/val/masks')
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=2)
    
    model = train_model(model, train_loader, val_loader, num_epochs=50, device=device)
    """
    
    # Example: Inference
    # Uncomment to run prediction on a new image
    """
    mask, overlay, num_cells = predict_cells(model, 'test_image.png', device=device)
    
    # Save results
    cv2.imwrite('predicted_mask.png', mask * 255)
    cv2.imwrite('overlay.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    """
    
    print("Setup complete! See comments in main() for usage examples.")


if __name__ == "__main__":
    main()
