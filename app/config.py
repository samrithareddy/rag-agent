from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    OPENAI_API_KEY: str
    PINECONE_API_KEY: str
    PINECONE_INDEX_NAME: str = "rag-enterprise-support"
    PINECONE_ENVIRONMENT: str = "us-east-1-aws"
    COHERE_API_KEY: str
    REDIS_URL: str = "redis://localhost:6379"
    AWS_ACCESS_KEY_ID: str = ""
    AWS_SECRET_ACCESS_KEY: str = ""
    AWS_REGION: str = "us-east-1"
    SQS_QUEUE_URL: str = ""
    S3_BUCKET_NAME: str = ""
    EMBEDDING_MODEL: str = "text-embedding-ada-002"
    LLM_MODEL: str = "gpt-4"
    CONFIDENCE_THRESHOLD_HIGH: float = 0.80
    CONFIDENCE_THRESHOLD_LOW: float = 0.65
    REDIS_TTL: int = 1800
    SESSION_WINDOW_SIZE: int = 10
    TOP_K_RECALL: int = 20
    TOP_K_PRECISION: int = 5

    class Config:
        env_file = ".env"
