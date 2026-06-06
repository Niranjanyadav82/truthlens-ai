
from fastapi import FastAPI
from app.routes import fake_news, image_detector

app = FastAPI(title="TruthLens AI")

app.include_router(fake_news.router)
app.include_router(image_detector.router)

@app.get("/")
def home():
    return {"message": "TruthLens AI Backend Running"}
