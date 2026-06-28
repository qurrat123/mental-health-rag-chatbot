from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    user_name: str
    message: str
    conversation_id: Optional[int] = None


class ChatResponse(BaseModel):
    conversation_id: int
    user_message: str
    assistant_response: str
    pipeline_run_id: int
    requires_rag: Optional[bool] = None