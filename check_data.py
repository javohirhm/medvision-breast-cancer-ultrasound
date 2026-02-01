"""
Data Validation Script
Run this BEFORE training to check your data structure
"""

import os
from glob import glob

DATA_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/training images"
TEST_DIR = "/Users/javohir/Downloads/Telegram Desktop/HackatonImages/test_images"

print("🔍 Checking data structure...\n")

# Check if directories exist
print("📁 Directory Check:")
if os.path.exists(DATA_DIR):
    print(f"  ✅ Training directory found: {DATA_DIR}")
else:
    print(f"  ❌ Training directory NOT found: {DATA_DIR}")
    exit(1)

if os.path.exists(TEST_DIR):
    print(f"  ✅ Test directory found: {TEST_DIR}")
else:
    print(f"  ❌ Test directory NOT found: {TEST_DIR}")
    exit(1)

# Check classification folders
print("\n📊 Classification Data:")
for class_name in ['normal', 'benign', 'malignant']:
    class_dir = os.path.join(DATA_DIR, class_name)
    if os.path.exists(class_dir):
        images = glob(os.path.join(class_dir, '*.*'))
        images = [f for f in images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        print(f"  ✅ {class_name}: {len(images)} images")
    else:
        print(f"  ❌ {class_name} folder not found!")

# Check segmentation folders and match pairs
print("\n🎯 Segmentation Data (Image-Mask Pairs):")

def count_pairs(img_dir, mask_dir, label):
    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        print(f"  ❌ {label}: Folders not found")
        return 0
    
    images = glob(os.path.join(img_dir, '*.png'))
    
    matched = 0
    unmatched = []
    
    for img_path in images:
        img_name = os.path.basename(img_path)
        # Remove extension: 1030825.png -> 1030825
        name_no_ext = os.path.splitext(img_name)[0]
        # Create mask name: 1030825_mask.png
        mask_name = f"{name_no_ext}_mask.png"
        mask_path = os.path.join(mask_dir, mask_name)
        
        if os.path.exists(mask_path):
            matched += 1
        else:
            unmatched.append(img_name)
    
    print(f"  {label}:")
    print(f"    • Total images: {len(images)}")
    print(f"    • Matched pairs: {matched}")
    if unmatched:
        print(f"    • Unmatched: {len(unmatched)} images")
        if len(unmatched) <= 5:
            for name in unmatched:
                print(f"        - {name}")
    
    return matched

benign_pairs = count_pairs(
    os.path.join(DATA_DIR, 'benign'),
    os.path.join(DATA_DIR, 'benignMasks'),
    'Benign'
)

malignant_pairs = count_pairs(
    os.path.join(DATA_DIR, 'malignant'),
    os.path.join(DATA_DIR, 'malignantMasks'),
    'Malignant'
)

total_pairs = benign_pairs + malignant_pairs
print(f"\n  ✅ Total segmentation pairs: {total_pairs}")

# Check test images
print("\n🧪 Test Data:")
test_images = glob(os.path.join(TEST_DIR, '*.*'))
test_images = [f for f in test_images if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
print(f"  ✅ Test images: {len(test_images)}")

# Summary
print("\n" + "="*50)
print("📋 SUMMARY")
print("="*50)

if total_pairs >= 200:
    print("✅ Segmentation data looks good!")
    print(f"   {total_pairs} image-mask pairs found")
else:
    print(f"⚠️  Warning: Only {total_pairs} segmentation pairs found")
    print("   You might want to check your mask file naming")

if len(test_images) > 0:
    print(f"✅ Test data looks good! {len(test_images)} images")
else:
    print("❌ No test images found!")

print("\n💡 Recommendations:")
if total_pairs >= 300:
    print("  • Your dataset is ready for training!")
    print("  • Expected training time: ~30-50 minutes")
elif total_pairs >= 200:
    print("  • Dataset is okay but might be small")
    print("  • Consider checking if all masks are correctly named")
else:
    print("  • ⚠️  Dataset might be too small")
    print("  • Check mask file naming conventions")

print("\n🚀 If everything looks good, run:")
print("   python3 train_segmentation.py")