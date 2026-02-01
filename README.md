# 🏥 Ultrasound Classification & Segmentation - Hackathon

## 📦 Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify your data structure:**
```
/Users/javohir/Downloads/Telegram Desktop/HackatonImages/
├── training_images/
│   ├── benign/          (class 1 images)
│   ├── benignMasks/     (masks for segmentation)
│   ├── malignant/       (class 2 images)
│   ├── malignantMasks/  (masks for segmentation)
│   ├── normal/          (class 0 images)
│   └── normalMasks/     (masks)
└── test_images/         (unlabeled test images)
```

## 🚀 Running Classification

```bash
python train_classification.py
```

**What it does:**
- Loads images from normal, benign, malignant folders
- Trains EfficientNet-B0 model (30 epochs)
- Uses data augmentation (flips, rotation, color jitter)
- Saves best model based on validation accuracy
- Generates predictions for test images
- Creates `classification_predictions.xlsx`

**Output:**
- `outputs/best_classification_model.pth` - trained model
- `outputs/classification_predictions.xlsx` - submission file

**Expected time:** ~15-30 minutes (depending on your hardware)

## 🎯 Next Steps

After classification is done, we'll build the segmentation model!

## 💡 Tips

- **GPU/MPS:** The script automatically uses GPU if available (CUDA or Apple MPS)
- **Monitoring:** Watch the validation accuracy - should reach 85-95%+
- **Early stopping:** If accuracy plateaus, you can stop early (Ctrl+C)
- **Batch size:** If you get memory errors, reduce BATCH_SIZE in the script

## 📊 Expected Results

- Training accuracy: 95%+
- Validation accuracy: 85-95%
- The model will print progress bars and metrics for each epoch

## 🐛 Troubleshooting

**"No module named 'timm'":**
```bash
pip install timm
```

**Memory error:**
- Reduce `BATCH_SIZE` from 16 to 8 or 4
- Reduce `IMG_SIZE` from 224 to 128

**Slow training:**
- Check if GPU/MPS is being used (should print at start)
- Reduce `NUM_EPOCHS` from 30 to 15-20