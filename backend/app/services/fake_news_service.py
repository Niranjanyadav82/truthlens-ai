from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="hamzab/roberta-fake-news-classification"
)

# Fake keyword patterns
fake_keywords = [
    "alien",
    "ufo",
    "ghost",
    "time travel",
    "captured parliament",
    "zombie",
    "dragon",
    "secret attack"
]

def predict_fake_news(text: str):

    lower_text = text.lower()

    # ======================================
    # Rule-Based Fake Detection
    # ======================================

    for keyword in fake_keywords:

        if keyword in lower_text:

            return {
                "label": "Fake News",
                "confidence": 99.99,
                "explanation": f"Suspicious keyword detected: '{keyword}'"
            }

    # ======================================
    # AI MODEL PREDICTION
    # ======================================

    result = classifier(text)[0]

    label = result["label"]
    confidence = round(result["score"] * 100, 2)

    # ======================================
    # Label Mapping
    # ======================================

    if label.upper() == "TRUE":
        final_label = "Real News"
    else:
        final_label = "Fake News"

    return {
        "label": final_label,
        "confidence": confidence,
        "explanation": "Prediction generated using AI fake-news model."
    }