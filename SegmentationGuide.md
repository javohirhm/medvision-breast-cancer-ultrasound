# 🎯 Segmentation Training Guide

## 🚀 Quick Start

```bash
python3 train_segmentation.py
```

## 📊 What This Does

1. **Loads image-mask pairs** from:
   - `benign/` + `benignMasks/`
   - `malignant/` + `malignantMasks/`
   - (Normal images are skipped - no lesions to segment)

2. **Trains U-Net** with ResNet34 encoder for 40 epochs

3. **Generates masks** for all test images

4. **Saves outputs**:
   - Model: `outputs/best_segmentation_model.pth`
   - Masks: `outputs/TeamName_Predicted_Masks/`
   - Each mask named: `ImageID_mask.png`

## ⏱️ Expected Time

- **~40-80 seconds per epoch** (M4 Mac)
- **Total training time**: ~30-50 minutes (40 epochs)
- **Prediction time**: ~5 seconds for all 125 test images

## 📈 What to Expect

```
🚀 Using Apple Silicon M4 with MPS acceleration!
📊 Loading segmentation data...
📁 Benign: ~200 image-mask pairs
📁 Malignant: ~180 image-mask pairs
✅ Total image-mask pairs: ~380

🧠 Creating U-Net model with ResNet34 encoder...
🔥 Warming up MPS...
✅ MPS warmed up!

🚀 Starting training...
Epoch 1/40
Training: 100%|████| Loss: 0.4521, Dice: 0.6234
📊 Val Dice: 0.7123
💾 Saved best model!

[... training continues ...]

🎉 Training completed! Best validation Dice: 0.85+

🔮 Generating segmentation masks for test images...
📁 Found 125 test images
✅ Segmentation masks saved to: outputs/TeamName_Predicted_Masks/
```

## 🎯 Target Metrics

- **Dice Score**: Aim for 0.75+ (good), 0.80+ (very good), 0.85+ (excellent)
- **Training Dice**: Should reach 0.90+
- **Validation Dice**: Should be 0.75-0.85

## 📁 Output Structure

```
outputs/
├── best_segmentation_model.pth
└── TeamName_Predicted_Masks/
    ├── IMG_0001_mask.png
    ├── IMG_0002_mask.png
    ├── IMG_0003_mask.png
    └── ... (125 masks total)
```

## ✅ Verify Results

After training, visualize your results:

```bash
python3 visualize_results.py
```

This creates `outputs/segmentation_preview.png` showing:
- Original images
- Predicted masks overlaid in red

## 🐛 Troubleshooting

### "No image-mask pairs found!"
Check your mask file naming. Masks should be:
- Same filename as image, OR
- Image filename + `_mask` suffix

Example:
```
benign/IMG_001.png → benignMasks/IMG_001.png
OR
benign/IMG_001.png → benignMasks/IMG_001_mask.png
```

### Out of Memory
Reduce batch size in script (line 28):
```python
BATCH_SIZE = 4  # instead of 8
```

### Low Dice Score (<0.6)
- Train for more epochs (increase NUM_EPOCHS)
- Check if masks are correctly loaded (white on black)
- Try different learning rate (increase to 3e-4 or decrease to 5e-5)

### All masks are empty
- Model needs more training epochs
- Check validation Dice - should be >0.5
- Verify training masks are not all black

## 💡 Tips for Better Results

1. **Monitor Dice Score**: It should steadily increase
2. **Early Stopping**: If Dice plateaus for 10 epochs, you can stop
3. **Check Visualizations**: Make sure masks make sense
4. **Batch Size**: 8 is good for M4, but you can try 16 if you have enough memory

## 🎓 Understanding Dice Score

- **Dice = 1.0**: Perfect overlap between prediction and ground truth
- **Dice = 0.85**: Very good (85% overlap)
- **Dice = 0.70**: Good (70% overlap)
- **Dice = 0.50**: Mediocre (50% overlap)
- **Dice = 0.00**: No overlap

## 🏆 Competition Scoring

Segmentation is worth **35 points** (most points in the hackathon).

Your Dice score directly affects your grade:
- **Dice > 0.80**: Excellent performance
- **Dice 0.70-0.80**: Good performance  
- **Dice 0.60-0.70**: Acceptable
- **Dice < 0.60**: Needs improvement

## 📦 Final Submission Checklist

After training completes:
- [ ] Check `outputs/classification_predictions.xlsx` exists
- [ ] Check `outputs/TeamName_Predicted_Masks/` has 125 PNG files
- [ ] Verify mask filenames: `ImageID_mask.png`
- [ ] Run visualization to verify masks look good
- [ ] Zip the masks folder for submission

## 🚀 Next Steps

After segmentation is done:
1. ✅ Build the user interface
2. ✅ Create presentation slides
3. ✅ Prepare for demo

Good luck! 🍀