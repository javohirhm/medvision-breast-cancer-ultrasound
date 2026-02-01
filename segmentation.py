"""
Breast Ultrasound Segmentation - U-Net
Hackathon Training Script
Optimized for M4 Mac with MPS (Metal Performance Shaders)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import cv2
from glob import glob
import platform
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==================== CONFIGURATION ====================
DATA_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/training images"
TEST_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/test_images"
OUTPUT_DIR = "./outputs"
MASK_OUTPUT_DIR = "./outputs/TeamName_Predicted_Masks"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MASK_OUTPUT_DIR, exist_ok=True)

# M4 Mac Detection and Optimization
IS_MAC = platform.system() == 'Darwin'
HAS_MPS = torch.backends.mps.is_available()

# Hyperparameters
IMG_SIZE = 256  # U-Net works well with 256x256
BATCH_SIZE = 8  # Smaller batch for segmentation (more memory intensive)
NUM_EPOCHS = 40
LEARNING_RATE = 1e-4

# Device configuration optimized for M4 Mac
if HAS_MPS:
    DEVICE = torch.device('mps')
    print(f"🚀 Using Apple Silicon M4 with MPS acceleration!")
    print(f"💎 Metal Performance Shaders enabled")
else:
    DEVICE = torch.device('cpu')
    print(f"⚠️  MPS not available, using CPU")

print(f"🔥 Device: {DEVICE}")
print(f"💻 Platform: {platform.platform()}")
print(f"🐍 PyTorch version: {torch.__version__}")

# ==================== DATASET ====================
class SegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        
        # Apply transformations
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        
        # Convert mask to float and normalize to [0, 1]
        mask = mask.float() / 255.0
        mask = mask.unsqueeze(0)  # Add channel dimension
        
        return image, mask

# ==================== DATA AUGMENTATION ====================
train_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=20, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.ElasticTransform(p=0.2),
    A.GridDistortion(p=0.2),
    A.Normalize(mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

# ==================== LOAD DATA ====================
def load_segmentation_data():
    """Load images and masks from benign and malignant folders"""
    all_images = []
    all_masks = []
    
    # Load benign images and masks
    benign_dir = os.path.join(DATA_DIR, 'benign')
    benign_mask_dir = os.path.join(DATA_DIR, 'benignMasks')
    
    if os.path.exists(benign_dir) and os.path.exists(benign_mask_dir):
        benign_images = sorted(glob(os.path.join(benign_dir, '*.png')))
        
        for img_path in benign_images:
            # Get filename: 1030825.png
            img_name = os.path.basename(img_path)
            # Remove extension: 1030825
            name_no_ext = os.path.splitext(img_name)[0]
            # Create mask name: 1030825_mask.png
            mask_name = f"{name_no_ext}_mask.png"
            mask_path = os.path.join(benign_mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                all_images.append(img_path)
                all_masks.append(mask_path)
            else:
                print(f"  ⚠️  No mask found for: {img_name}")
    
    benign_count = len(all_images)
    print(f"📁 Benign: {benign_count} image-mask pairs")
    
    # Load malignant images and masks
    malignant_dir = os.path.join(DATA_DIR, 'malignant')
    malignant_mask_dir = os.path.join(DATA_DIR, 'malignantMasks')
    
    if os.path.exists(malignant_dir) and os.path.exists(malignant_mask_dir):
        malignant_images = sorted(glob(os.path.join(malignant_dir, '*.png')))
        
        for img_path in malignant_images:
            # Get filename: 1030825.png
            img_name = os.path.basename(img_path)
            # Remove extension: 1030825
            name_no_ext = os.path.splitext(img_name)[0]
            # Create mask name: 1030825_mask.png
            mask_name = f"{name_no_ext}_mask.png"
            mask_path = os.path.join(malignant_mask_dir, mask_name)
            
            if os.path.exists(mask_path):
                all_images.append(img_path)
                all_masks.append(mask_path)
            else:
                print(f"  ⚠️  No mask found for: {img_name}")
    
    malignant_count = len(all_images) - benign_count
    print(f"📁 Malignant: {malignant_count} image-mask pairs")
    
    return all_images, all_masks

# Load data
print("\n📊 Loading segmentation data...")
all_images, all_masks = load_segmentation_data()
print(f"✅ Total image-mask pairs: {len(all_images)}")

if len(all_images) == 0:
    print("❌ ERROR: No image-mask pairs found!")
    print("Please check that your mask files are named correctly.")
    exit(1)

# Split into train and validation
train_imgs, val_imgs, train_masks, val_masks = train_test_split(
    all_images, all_masks, test_size=0.2, random_state=42
)

print(f"📈 Train: {len(train_imgs)} pairs")
print(f"📉 Val: {len(val_imgs)} pairs")

# Create datasets
train_dataset = SegmentationDataset(train_imgs, train_masks, transform=train_transform)
val_dataset = SegmentationDataset(val_imgs, val_masks, transform=val_transform)

# Create dataloaders (num_workers=0 for Mac compatibility)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                        num_workers=0, pin_memory=False)

# ==================== MODEL ====================
print("\n🧠 Creating U-Net model with ResNet34 encoder...")
model = smp.Unet(
    encoder_name="resnet34",        # Pretrained ResNet34 encoder
    encoder_weights="imagenet",      # Use ImageNet pretrained weights
    in_channels=3,                   # RGB images
    classes=1,                       # Binary segmentation
    activation=None,                 # We'll use sigmoid in loss
)
model = model.to(DEVICE)

# MPS warmup
if HAS_MPS:
    print("🔥 Warming up MPS...")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    _ = model(dummy_input)
    print("✅ MPS warmed up!")

# ==================== LOSS FUNCTIONS ====================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2. * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice

class CombinedLoss(nn.Module):
    def __init__(self):
        super(CombinedLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    
    def forward(self, pred, target):
        return self.bce(pred, target) + self.dice(pred, target)

criterion = CombinedLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

# ==================== METRICS ====================
def dice_coefficient(pred, target, threshold=0.5):
    """Calculate Dice coefficient"""
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    
    pred = pred.view(-1)
    target = target.view(-1)
    
    intersection = (pred * target).sum()
    dice = (2. * intersection) / (pred.sum() + target.sum() + 1e-8)
    
    return dice.item()

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    
    pbar = tqdm(loader, desc='Training')
    for images, masks in pbar:
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        dice = dice_coefficient(outputs, masks)
        running_dice += dice
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dice': f'{dice:.4f}'})
    
    return running_loss / len(loader), running_dice / len(loader)

def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    
    with torch.no_grad():
        for images, masks in tqdm(loader, desc='Validating'):
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            running_loss += loss.item()
            dice = dice_coefficient(outputs, masks)
            running_dice += dice
    
    return running_loss / len(loader), running_dice / len(loader)

# Training loop
print("\n🚀 Starting training...")
best_dice = 0.0

for epoch in range(NUM_EPOCHS):
    print(f"\n{'='*50}")
    print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
    print(f"{'='*50}")
    
    train_loss, train_dice = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_dice = validate(model, val_loader, criterion)
    
    print(f"\n📊 Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
    print(f"📊 Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
    
    # Learning rate scheduling
    scheduler.step(val_dice)
    
    # Save best model
    if val_dice > best_dice:
        best_dice = val_dice
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_segmentation_model.pth'))
        print(f"💾 Saved best model! (Val Dice: {val_dice:.4f})")

print(f"\n🎉 Training completed! Best validation Dice: {best_dice:.4f}")

# ==================== INFERENCE ON TEST SET ====================
print("\n🔮 Generating segmentation masks for test images...")

# Load best model
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_segmentation_model.pth')))
model.eval()

# Get test images
test_images = glob(os.path.join(TEST_DIR, '*.*'))
test_images = [f for f in test_images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
print(f"📁 Found {len(test_images)} test images")

# Predict
with torch.no_grad():
    for img_path in tqdm(test_images, desc='Generating masks'):
        # Get image ID (filename without extension)
        image_id = os.path.splitext(os.path.basename(img_path))[0]
        
        # Load and transform image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        original_size = image.shape[:2]  # Save original size
        
        # Transform
        transformed = val_transform(image=image)
        image_tensor = transformed['image'].unsqueeze(0).to(DEVICE)
        
        # Predict
        output = model(image_tensor)
        output = torch.sigmoid(output)
        
        # Convert to binary mask
        mask = output.squeeze().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8) * 255
        
        # Resize back to original size
        mask = cv2.resize(mask, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)
        
        # Save mask
        mask_filename = f"{image_id}_mask.png"
        mask_path = os.path.join(MASK_OUTPUT_DIR, mask_filename)
        cv2.imwrite(mask_path, mask)

print(f"\n✅ Segmentation masks saved to: {MASK_OUTPUT_DIR}")
print(f"📋 Total masks generated: {len(test_images)}")

# Verify some masks
mask_files = os.listdir(MASK_OUTPUT_DIR)
print(f"\n📂 Sample mask files:")
for mask_file in mask_files[:5]:
    print(f"  {mask_file}")

print("\n✨ Segmentation complete!")
print(f"\n📦 Submission files ready:")
print(f"  1. Classification: {os.path.join(OUTPUT_DIR, 'classification_predictions.xlsx')}")
print(f"  2. Segmentation: {MASK_OUTPUT_DIR}/")