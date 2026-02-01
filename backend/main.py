"""
Medical AI Backend - Breast Ultrasound Analysis
FastAPI server for classification and segmentation inference
"""

import os
import io
import time
import base64
from typing import Optional
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
import timm
import segmentation_models_pytorch as smp
import numpy as np
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import cv2

# ==================== CONFIGURATION ====================
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
CLASSIFICATION_MODEL_PATH = os.path.join(MODEL_DIR, "best_classification_model.pth")
SEGMENTATION_MODEL_PATH = os.path.join(MODEL_DIR, "best_segmentation_model.pth")

# Class names and colors
CLASS_NAMES = ["Normal", "Benign", "Malignant"]
CLASS_COLORS = {
    "Normal": "#10B981",    # Green
    "Benign": "#F59E0B",    # Yellow/Amber
    "Malignant": "#EF4444"  # Red
}

# Image sizes
CLASSIFICATION_SIZE = 224
SEGMENTATION_SIZE = 256

# Device configuration
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
    print("Using Apple Silicon MPS acceleration")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
    print("Using CUDA GPU acceleration")
else:
    DEVICE = torch.device("cpu")
    print("Using CPU")

# ==================== GLOBAL MODELS ====================
classification_model = None
segmentation_model = None

# ==================== TRANSFORMS ====================
classification_transform = transforms.Compose([
    transforms.Resize((CLASSIFICATION_SIZE, CLASSIFICATION_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

segmentation_transform = transforms.Compose([
    transforms.Resize((SEGMENTATION_SIZE, SEGMENTATION_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ==================== MODEL LOADING ====================
def load_models():
    """Load classification and segmentation models"""
    global classification_model, segmentation_model

    print("Loading classification model...")
    classification_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=3)

    if os.path.exists(CLASSIFICATION_MODEL_PATH):
        state_dict = torch.load(CLASSIFICATION_MODEL_PATH, map_location=DEVICE, weights_only=True)
        classification_model.load_state_dict(state_dict)
        print(f"Loaded classification model from {CLASSIFICATION_MODEL_PATH}")
    else:
        print(f"WARNING: Classification model not found at {CLASSIFICATION_MODEL_PATH}")

    classification_model = classification_model.to(DEVICE)
    classification_model.eval()

    print("Loading segmentation model...")
    segmentation_model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    if os.path.exists(SEGMENTATION_MODEL_PATH):
        state_dict = torch.load(SEGMENTATION_MODEL_PATH, map_location=DEVICE, weights_only=True)
        segmentation_model.load_state_dict(state_dict)
        print(f"Loaded segmentation model from {SEGMENTATION_MODEL_PATH}")
    else:
        print(f"WARNING: Segmentation model not found at {SEGMENTATION_MODEL_PATH}")

    segmentation_model = segmentation_model.to(DEVICE)
    segmentation_model.eval()

    # Warmup
    print("Warming up models...")
    with torch.no_grad():
        dummy_class = torch.randn(1, 3, CLASSIFICATION_SIZE, CLASSIFICATION_SIZE).to(DEVICE)
        dummy_seg = torch.randn(1, 3, SEGMENTATION_SIZE, SEGMENTATION_SIZE).to(DEVICE)
        _ = classification_model(dummy_class)
        _ = segmentation_model(dummy_seg)
    print("Models loaded and ready!")

# ==================== LIFESPAN ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup"""
    load_models()
    yield
    print("Shutting down...")

# ==================== FASTAPI APP ====================
app = FastAPI(
    title="Medical AI - Breast Ultrasound Analysis",
    description="AI-powered breast ultrasound classification and tumor segmentation",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== HELPER FUNCTIONS ====================
def preprocess_image(image: Image.Image, transform) -> torch.Tensor:
    """Preprocess image for model inference"""
    if image.mode != "RGB":
        image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    return tensor

def mask_to_base64(mask: np.ndarray) -> str:
    """Convert numpy mask to base64 PNG"""
    mask_uint8 = (mask * 255).astype(np.uint8)
    _, buffer = cv2.imencode('.png', mask_uint8)
    return base64.b64encode(buffer).decode('utf-8')

def create_overlay(original: Image.Image, mask: np.ndarray, alpha: float = 0.4) -> str:
    """Create overlay of mask on original image"""
    original_np = np.array(original.convert("RGB"))
    original_resized = cv2.resize(original_np, (mask.shape[1], mask.shape[0]))

    # Create colored mask (red for tumor regions)
    colored_mask = np.zeros_like(original_resized, dtype=np.uint8)
    mask_uint8 = (mask * 255).astype(np.uint8)
    colored_mask[:, :, 2] = mask_uint8  # Red channel

    # Create overlay - blend where mask is present
    overlay = original_resized.copy()
    mask_bool = mask > 0.5
    if np.any(mask_bool):
        overlay[mask_bool] = cv2.addWeighted(
            original_resized[mask_bool].reshape(-1, 3),
            1 - alpha,
            colored_mask[mask_bool].reshape(-1, 3),
            alpha,
            0
        ).reshape(-1, 3)

    _, buffer = cv2.imencode('.png', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buffer).decode('utf-8')

def get_risk_assessment(class_name: str, confidence: float) -> dict:
    """Generate risk assessment based on classification"""
    if class_name == "Normal":
        risk_level = "Low"
        risk_color = "#10B981"
        recommendations = [
            "No suspicious findings detected",
            "Continue routine screening as recommended",
            "Maintain regular check-up schedule"
        ]
    elif class_name == "Benign":
        risk_level = "Medium"
        risk_color = "#F59E0B"
        recommendations = [
            "Benign lesion detected - likely non-cancerous",
            "Follow-up imaging recommended in 6 months",
            "Consult with specialist for confirmation",
            "Monitor for any changes in size or characteristics"
        ]
    else:  # Malignant
        risk_level = "High"
        risk_color = "#EF4444"
        recommendations = [
            "Suspicious findings require immediate attention",
            "Biopsy strongly recommended for confirmation",
            "Urgent referral to oncology specialist advised",
            "Additional imaging studies may be needed"
        ]

    # Adjust based on confidence
    if confidence < 0.7:
        recommendations.insert(0, "⚠️ Low confidence - consider additional imaging")

    return {
        "risk_level": risk_level,
        "risk_color": risk_color,
        "recommendations": recommendations
    }

def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64"""
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')

# ==================== API ENDPOINTS ====================
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Medical AI - Breast Ultrasound Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Upload image for analysis",
            "GET /health": "Health check",
            "GET /model-info": "Model information"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "device": str(DEVICE),
        "models_loaded": classification_model is not None and segmentation_model is not None
    }

@app.get("/model-info")
async def model_info():
    """Return model information"""
    return {
        "classification": {
            "architecture": "EfficientNet-B0",
            "input_size": CLASSIFICATION_SIZE,
            "classes": CLASS_NAMES,
            "framework": "PyTorch + timm"
        },
        "segmentation": {
            "architecture": "U-Net",
            "encoder": "ResNet-34",
            "input_size": SEGMENTATION_SIZE,
            "output": "Binary mask",
            "framework": "PyTorch + segmentation-models-pytorch"
        },
        "device": str(DEVICE),
        "disclaimer": "This AI system is for research and demonstration purposes only. Not intended for clinical diagnosis."
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Analyze ultrasound image
    Returns classification and segmentation results
    """
    start_time = time.time()

    # Validate file type
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (PNG, JPEG)")

    try:
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        original_size = image.size

        # Store original for overlay
        original_image = image.copy()

        # Classification inference
        class_input = preprocess_image(image, classification_transform)
        with torch.no_grad():
            class_output = classification_model(class_input)
            probabilities = F.softmax(class_output, dim=1)[0]
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item()

        # Get all probabilities
        prob_dict = {CLASS_NAMES[i]: round(probabilities[i].item(), 4) for i in range(3)}

        # Segmentation inference
        seg_input = preprocess_image(image, segmentation_transform)
        with torch.no_grad():
            seg_output = segmentation_model(seg_input)
            seg_mask = torch.sigmoid(seg_output)[0, 0].cpu().numpy()

        # Threshold mask
        binary_mask = (seg_mask > 0.5).astype(np.float32)

        # Calculate tumor metrics
        tumor_pixels = int(np.sum(binary_mask))
        total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
        tumor_percentage = round((tumor_pixels / total_pixels) * 100, 2)

        # Create visualizations
        mask_base64 = mask_to_base64(binary_mask)
        overlay_base64 = create_overlay(original_image, binary_mask)
        original_base64 = image_to_base64(original_image.resize((SEGMENTATION_SIZE, SEGMENTATION_SIZE)))

        # Get risk assessment
        class_name = CLASS_NAMES[predicted_class]
        risk_assessment = get_risk_assessment(class_name, confidence)

        # Calculate processing time
        processing_time = round((time.time() - start_time) * 1000, 2)

        return JSONResponse(content={
            "success": True,
            "classification": {
                "label": class_name,
                "class_id": predicted_class,
                "confidence": round(confidence, 4),
                "confidence_percent": round(confidence * 100, 1),
                "probabilities": prob_dict,
                "color": CLASS_COLORS[class_name]
            },
            "segmentation": {
                "mask_base64": mask_base64,
                "overlay_base64": overlay_base64,
                "original_base64": original_base64,
                "tumor_area_pixels": tumor_pixels,
                "tumor_percentage": tumor_percentage,
                "mask_size": [SEGMENTATION_SIZE, SEGMENTATION_SIZE]
            },
            "risk_assessment": risk_assessment,
            "metadata": {
                "original_size": list(original_size),
                "processing_time_ms": processing_time,
                "filename": file.filename,
                "device": str(DEVICE)
            },
            "disclaimer": "This analysis is for research/demonstration purposes only. Not for clinical diagnosis. Always consult qualified medical professionals."
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/batch-predict")
async def batch_predict(files: list[UploadFile] = File(...)):
    """
    Analyze multiple ultrasound images
    Returns classification and segmentation results for each
    """
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 images per batch")

    results = []
    for file in files:
        try:
            # Reuse single predict logic
            file.file.seek(0)
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))

            # Classification
            class_input = preprocess_image(image, classification_transform)
            with torch.no_grad():
                class_output = classification_model(class_input)
                probabilities = F.softmax(class_output, dim=1)[0]
                predicted_class = torch.argmax(probabilities).item()
                confidence = probabilities[predicted_class].item()

            class_name = CLASS_NAMES[predicted_class]

            results.append({
                "filename": file.filename,
                "success": True,
                "classification": {
                    "label": class_name,
                    "confidence": round(confidence, 4),
                    "color": CLASS_COLORS[class_name]
                }
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "success": False,
                "error": str(e)
            })

    return JSONResponse(content={
        "success": True,
        "total": len(files),
        "results": results
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
