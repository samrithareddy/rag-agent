import json
import time
from typing import List, Optional

import boto3

from app.models.schemas import Source


class FallbackService:
    def __init__(self, sqs_queue_url: str, aws_region: str = "us-east-1"):
        self.queue_url = sqs_queue_url
        self.sqs = boto3.client("sqs", region_name=aws_region)

    async def route_to_human(
        self,
        session_id: str,
        user_id: str,
        query: str,
        partial_answer: str,
        sources: List[Source],
        confidence_score: float,
    ) -> str:
        payload = {
            "session_id": session_id,
            "user_id": user_id,
            "query": query,
            "partial_answer": partial_answer,
            "confidence_score": confidence_score,
            "sources": [s.model_dump() for s in sources],
            "timestamp": time.time(),
        }
        response = self.sqs.send_message(
            QueueUrl=self.queue_url,
            MessageBody=json.dumps(payload),
            MessageAttributes={
                "confidence_score": {
                    "DataType": "Number",
                    "StringValue": str(confidence_score),
                }
            },
        )
        return response["MessageId"]
