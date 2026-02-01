"""
Breast Ultrasound Classification - EfficientNet-B0
Hackathon Training Script
Optimized for M4 Mac with MPS (Metal Performance Shaders)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd
from glob import glob
import platform

# ==================== CONFIGURATION ====================
DATA_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/training images"
TEST_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/test_images"
OUTPUT_DIR = "./outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# M4 Mac Detection and Optimization
IS_MAC = platform.system() == 'Darwin'
HAS_MPS = torch.backends.mps.is_available()

# Hyperparameters
IMG_SIZE = 224
BATCH_SIZE = 16  # M4 can handle this easily
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
NUM_CLASSES = 3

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

# Class mapping
CLASS_NAMES = ['normal', 'benign', 'malignant']
CLASS_TO_IDX = {'normal': 0, 'benign': 1, 'malignant': 2}

# ==================== DATASET ====================
class UltrasoundDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ==================== DATA AUGMENTATION ====================
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

# ==================== LOAD DATA ====================
def load_training_data():
    """Load all training images and labels"""
    all_images = []
    all_labels = []
    
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATA_DIR, class_name)
        class_idx = CLASS_TO_IDX[class_name]
        
        # Get all image files
        image_files = glob(os.path.join(class_dir, '*.*'))
        # Filter out non-image files
        image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        print(f"📁 {class_name}: {len(image_files)} images")
        
        all_images.extend(image_files)
        all_labels.extend([class_idx] * len(image_files))
    
    return all_images, all_labels

# Load data
print("\n📊 Loading training data...")
all_images, all_labels = load_training_data()
print(f"✅ Total images: {len(all_images)}")

# Split into train and validation
train_imgs, val_imgs, train_labels, val_labels = train_test_split(
    all_images, all_labels, test_size=0.2, random_state=42, stratify=all_labels
)

print(f"📈 Train: {len(train_imgs)} images")
print(f"📉 Val: {len(val_imgs)} images")

# Create datasets
train_dataset = UltrasoundDataset(train_imgs, train_labels, transform=train_transform)
val_dataset = UltrasoundDataset(val_imgs, val_labels, transform=val_transform)

# Create dataloaders (num_workers=0 for Mac compatibility)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=0, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                        num_workers=0, pin_memory=False)

# ==================== MODEL ====================
print("\n🧠 Creating EfficientNet-B0 model...")
model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=NUM_CLASSES)
model = model.to(DEVICE)

if HAS_MPS:
    print("🔥 Warming up MPS...")
    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    _ = model(dummy_input)
    print("✅ MPS warmed up!")

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)

# ==================== TRAINING ====================
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    return running_loss / len(loader), 100. * correct / total

def validate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(loader, desc='Validating'):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return running_loss / len(loader), 100. * correct / total

# Training loop
print("\n🚀 Starting training...")
best_acc = 0.0

for epoch in range(NUM_EPOCHS):
    print(f"\n{'='*50}")
    print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
    print(f"{'='*50}")
    
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    val_loss, val_acc = validate(model, val_loader, criterion)
    
    print(f"\n📊 Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"📊 Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    
    # Learning rate scheduling
    scheduler.step(val_acc)
    
    # Save best model
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, 'best_classification_model.pth'))
        print(f"💾 Saved best model! (Val Acc: {val_acc:.2f}%)")

print(f"\n🎉 Training completed! Best validation accuracy: {best_acc:.2f}%")

# ==================== INFERENCE ON TEST SET ====================
print("\n🔮 Generating predictions for test images...")

# Load best model
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'best_classification_model.pth')))
model.eval()

# Get test images
test_images = glob(os.path.join(TEST_DIR, '*.*'))
test_images = [f for f in test_images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
print(f"📁 Found {len(test_images)} test images")

# Predict
predictions = []
image_ids = []

with torch.no_grad():
    for img_path in tqdm(test_images, desc='Predicting'):
        # Get image ID (filename without extension)
        image_id = os.path.splitext(os.path.basename(img_path))[0]
        
        # Load and transform image
        image = Image.open(img_path).convert('RGB')
        image_tensor = val_transform(image).unsqueeze(0).to(DEVICE)
        
        # Predict
        output = model(image_tensor)
        _, predicted = output.max(1)
        
        image_ids.append(image_id)
        predictions.append(predicted.item())

# Create submission DataFrame
submission_df = pd.DataFrame({
    'Image_ID': image_ids,
    'Label': predictions
})

# Save to Excel
excel_path = os.path.join(OUTPUT_DIR, 'classification_predictions.xlsx')
submission_df.to_excel(excel_path, index=False)
print(f"\n✅ Predictions saved to: {excel_path}")

# Print sample predictions
print("\n📋 Sample predictions:")
print(submission_df.head(10))

# Print class distribution
print("\n📊 Prediction distribution:")
for class_idx, class_name in enumerate(CLASS_NAMES):
    count = (submission_df['Label'] == class_idx).sum()
    print(f"  {class_name} (Class {class_idx}): {count} images")

print("\n✨ Classification complete!")