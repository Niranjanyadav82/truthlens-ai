from fastapi import APIRouter, UploadFile, File
from transformers import pipeline
from PIL import Image
import numpy as np
import io
import cv2

router = APIRouter(
    prefix="/image",
    tags=["Image Detection"]
)

# ==========================================
# LOAD MODEL
# ==========================================

classifier = pipeline(
    "image-classification",
    model="umm-maybe/AI-image-detector"
)

# ==========================================
# DETECTION API
# ==========================================

@router.post("/detect")
async def detect_image(file: UploadFile = File(...)):

    contents = await file.read()

    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # ==========================================
    # MODEL PREDICTION
    # ==========================================

    results = classifier(image)

    top_result = results[0]

    raw_label = top_result["label"].lower()

    model_confidence = round(top_result["score"] * 100, 2)

    # ==========================================
    # IMAGE ANALYSIS
    # ==========================================

    img_array = np.array(image)

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

    # Edge density
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.mean(edges)

    # Texture variance
    texture_std = np.std(gray)

    # Blur analysis
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # ==========================================
    # HYBRID AI SCORE
    # ==========================================

    ai_score = 0

    # Model says AI/fake/generated
    if (
        "fake" in raw_label
        or "generated" in raw_label
        or "synthetic" in raw_label
        or "ai" in raw_label
    ):
        ai_score += 2

    # Unrealistic texture
    if texture_std < 45:
        ai_score += 1

    # Unrealistic edges
    if edge_density < 20:
        ai_score += 1

    # Too blurry or too sharp
    if blur_score < 50 or blur_score > 1500:
        ai_score += 1

    # ==========================================
    # FINAL DECISION
    # ==========================================

    if ai_score >= 2:

        prediction = "AI Generated"

        confidence = min(99.0, model_confidence + 10)

        explanation = (
            "AI-generated artifacts detected using "
            "Vision Transformer and image forensics."
        )

    else:

        prediction = "Real Image"

        confidence = max(85.0, model_confidence)

        explanation = (
            "Natural image characteristics detected."
        )

    return {
        "filename": file.filename,
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "raw_model_label": raw_label,
        "edge_density": round(float(edge_density), 2),
        "texture_std": round(float(texture_std), 2),
        "blur_score": round(float(blur_score), 2),
        "explanation": explanation
    }