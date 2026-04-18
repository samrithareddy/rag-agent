import json
import time
from typing import List, Optional
from datetime import datetime

import redis.asyncio as aioredis

from app.models.schemas import SessionTurn


class RedisMemoryService:
    def __init__(self, redis_url: str, ttl: int = 1800, window_size: int = 10):
        self.redis = aioredis.from_url(redis_url, decode_responses=True)
        self.ttl = ttl
        self.window_size = window_size

    def _key(self, user_id: str, session_id: str) -> str:
        return f"session:{user_id}:{session_id}"

    async def get_history(self, user_id: str, session_id: str) -> List[dict]:
        key = self._key(user_id, session_id)
        raw = await self.redis.hget(key, "turns")
        if not raw:
            return []
        return json.loads(raw)

    async def add_turn(self, user_id: str, session_id: str, role: str, content: str):
        key = self._key(user_id, session_id)
        now = datetime.utcnow().isoformat()

        pipe = self.redis.pipeline()
        raw = await self.redis.hget(key, "turns")
        turns = json.loads(raw) if raw else []

        turns.append({"role": role, "content": content, "timestamp": now})

        # Keep only the last N turns
        if len(turns) > self.window_size:
            turns = turns[-self.window_size:]

        exists = await self.redis.exists(key)
        created_at = await self.redis.hget(key, "created_at") if exists else now

        await pipe.hset(key, mapping={
            "turns": json.dumps(turns),
            "created_at": created_at or now,
            "last_active": now,
            "turn_count": len(turns),
        })
        await pipe.expire(key, self.ttl)
        await pipe.execute()

    async def get_session(self, user_id: str, session_id: str) -> Optional[dict]:
        key = self._key(user_id, session_id)
        data = await self.redis.hgetall(key)
        if not data:
            return None
        data["turns"] = json.loads(data.get("turns", "[]"))
        return data

    async def delete_session(self, user_id: str, session_id: str) -> bool:
        key = self._key(user_id, session_id)
        result = await self.redis.delete(key)
        return result > 0

    async def format_for_prompt(self, user_id: str, session_id: str) -> str:
        turns = await self.get_history(user_id, session_id)
        if not turns:
            return ""
        lines = []
        for t in turns:
            role = "User" if t["role"] == "user" else "Assistant"
            lines.append(f"{role}: {t['content']}")
        return "\n".join(lines)

    async def ping(self) -> bool:
        try:
            return await self.redis.ping()
        except Exception:
            return False
