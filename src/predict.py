from typing import List
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from fastapi_cache import FastAPICache
from fastapi_cache.backends.redis import RedisBackend
from fastapi_cache.decorator import cache
from pydantic import BaseModel
from redis import asyncio as redis_asyncio
from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

logger = logging.getLogger(__name__)
logger.info("Loading sentiment model...")

model_path = "./distilbert-base-uncased-finetuned-sst2"
model      = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer  = AutoTokenizer.from_pretrained(model_path)

classifier = pipeline(
    task      = "text-classification",
    model     = model,
    tokenizer = tokenizer,
    device    = -1,
    top_k     = None
)

ML_THREAD_POOL  = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ml-inference")
LOCAL_REDIS_URL = "redis://localhost:6379"


@asynccontextmanager
async def lifespan(app: FastAPI):
    host_url = os.environ.get("REDIS_URL", LOCAL_REDIS_URL)
    logger.info(f"Using Redis at {host_url}")
    redis = redis_asyncio.from_url(
        host_url,
        encoding="utf8",
        decode_responses=True,
    )

    FastAPICache.init(RedisBackend(redis), prefix="fastapi-cache-project")

    try:
        yield
    finally:
        await redis.close()


sub_application_sentiment_predict = FastAPI(lifespan=lifespan)


class SentimentRequest(BaseModel):
    text: List[str]


class Sentiment(BaseModel):
    label: str
    score: float


class SentimentResponse(BaseModel):
    # pipeline(top_k=None) => List[List[{label, score}]]
    predictions: List[List[Sentiment]]


@sub_application_sentiment_predict.post(
    "/bulk-predict",
    response_model=SentimentResponse,
)
@cache(expire=600)
async def predict(sentiments: SentimentRequest):
    loop = asyncio.get_running_loop()

    preds = await loop.run_in_executor(
        ML_THREAD_POOL,
        lambda: classifier(
            sentiments.text,
            truncation=True,
            max_length=256,
        ),
    )

    return {"predictions": preds}


@sub_application_sentiment_predict.get("/health")
async def health():
    return {"status": "healthy"}