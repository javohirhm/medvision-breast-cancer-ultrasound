"""
Visualize Segmentation Results
Quick script to verify your masks look good
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import os
import random

# Paths
TEST_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/test_images"
MASK_DIR = "./outputs/TeamName_Predicted_Masks"

# Get random test images
test_images = glob(os.path.join(TEST_DIR, '*.*'))
test_images = [f for f in test_images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

# Randomly select 6 images
random.seed(42)
sample_images = random.sample(test_images, min(6, len(test_images)))

# Create visualization
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('Segmentation Results Preview', fontsize=16, fontweight='bold')

for idx, img_path in enumerate(sample_images):
    row = idx // 2
    col = (idx % 2) * 2
    
    # Load image
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Load corresponding mask
    image_id = os.path.splitext(os.path.basename(img_path))[0]
    mask_path = os.path.join(MASK_DIR, f"{image_id}_mask.png")
    
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Create overlay
        overlay = image.copy()
        overlay[mask > 127] = [255, 0, 0]  # Red for segmented region
        blended = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        
        # Plot original image
        axes[row, col].imshow(image)
        axes[row, col].set_title(f'{image_id}', fontsize=10)
        axes[row, col].axis('off')
        
        # Plot with mask overlay
        axes[row, col + 1].imshow(blended)
        axes[row, col + 1].set_title('Predicted Mask', fontsize=10)
        axes[row, col + 1].axis('off')
    else:
        axes[row, col].text(0.5, 0.5, 'Mask not found', ha='center', va='center')
        axes[row, col].axis('off')
        axes[row, col + 1].axis('off')

plt.tight_layout()
plt.savefig('./outputs/segmentation_preview.png', dpi=150, bbox_inches='tight')
print("✅ Visualization saved to: ./outputs/segmentation_preview.png")
print("📊 Open this image to verify your segmentation masks look good!")
plt.close()

# Print statistics
masks = glob(os.path.join(MASK_DIR, '*.png'))
print(f"\n📈 Segmentation Statistics:")
print(f"  Total masks generated: {len(masks)}")

# Check if masks have content
non_empty = 0
for mask_path in masks:
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask.max() > 0:
        non_empty += 1

print(f"  Non-empty masks: {non_empty}")
print(f"  Empty masks: {len(masks) - non_empty}")

if non_empty == 0:
    print("\n⚠️  WARNING: All masks are empty! The model might not be trained well.")
else:
    print(f"\n✅ {(non_empty/len(masks)*100):.1f}% of masks contain predictions")