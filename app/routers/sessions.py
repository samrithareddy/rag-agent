from fastapi import APIRouter, Depends, HTTPException

from app.models.schemas import SessionResponse, SessionTurn
from app.services.memory import RedisMemoryService
from app.dependencies import get_memory

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: str,
    user_id: str,
    memory: RedisMemoryService = Depends(get_memory),
):
    data = await memory.get_session(user_id, session_id)
    if not data:
        raise HTTPException(status_code=404, detail="Session not found.")

    turns = [SessionTurn(**t) for t in data.get("turns", [])]
    return SessionResponse(
        session_id=session_id,
        user_id=user_id,
        turns=turns,
        turn_count=int(data.get("turn_count", len(turns))),
        created_at=data.get("created_at", ""),
        last_active=data.get("last_active", ""),
    )


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    user_id: str,
    memory: RedisMemoryService = Depends(get_memory),
):
    deleted = await memory.delete_session(user_id, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"message": "Session deleted successfully."}
