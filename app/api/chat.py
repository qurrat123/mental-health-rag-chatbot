from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import PipelineRun
from app.schemas import ChatRequest, ChatResponse
from app.crud import (
    get_or_create_user,
    get_or_create_conversation,
    save_message,
)
from app.rag.snapshot import load_snapshot_context, update_snapshot_after_pipeline
from app.rag.pipeline import run_pipeline, finalize_pipeline_run


router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    user = get_or_create_user(db, request.user_name)

    conversation = get_or_create_conversation(
        db=db,
        user_id=user.id,
        conversation_id=request.conversation_id,
        title=request.message[:80],
    )

    snapshot_context = load_snapshot_context(db, conversation.id)

    user_message = save_message(
        db=db,
        conversation_id=conversation.id,
        role="user",
        content=request.message,
    )

    pipeline_run = PipelineRun(
        conversation_id=conversation.id,
        user_message_id=user_message.id,
        status="started",
        requires_rag=None,
    )
    db.add(pipeline_run)
    db.commit()
    db.refresh(pipeline_run)

    try:
        pipeline_result = run_pipeline(
            user_query=request.message,
            snapshot_context=snapshot_context,
            db=db,
            pipeline_run_id=pipeline_run.id,
        )

        finalize_pipeline_run(
            db=db,
            pipeline_run_id=pipeline_run.id,
            conversation_id=conversation.id,
            assistant_response=pipeline_result["assistant_response"],
            requires_rag=pipeline_result["requires_rag"],
        )

        update_snapshot_after_pipeline(
            db=db,
            conversation_id=conversation.id,
            user_query=request.message,
            rewritten_query=pipeline_result["rewritten_query"],
            requires_rag=pipeline_result["requires_rag"],
            response_type=pipeline_result["response_type"],
            assistant_response=pipeline_result["assistant_response"],
        )

        return ChatResponse(
            conversation_id=conversation.id,
            user_message=request.message,
            assistant_response=pipeline_result["assistant_response"],
            pipeline_run_id=pipeline_run.id,
            requires_rag=pipeline_result["requires_rag"],
        )

    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline failed: {str(exc)}",
        ) from exc
