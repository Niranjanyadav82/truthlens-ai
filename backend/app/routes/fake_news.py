
from fastapi import APIRouter
from pydantic import BaseModel
from app.services.fake_news_service import predict_fake_news

router = APIRouter(prefix="/fake-news", tags=["Fake News"])

class NewsRequest(BaseModel):
    text: str

@router.post("/predict")
def predict(data: NewsRequest):
    result = predict_fake_news(data.text)
    return result
