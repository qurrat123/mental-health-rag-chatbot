from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import (
    LLMCall,
    QueryRewrite,
    RAGDecision,
    FinalResponse,
    PipelineRun,
    Message,
)
from app.rag.llm_client import MODEL_CONFIGS
from app.rag.query_rewriter import rewrite_query
from app.rag.orchestrator import decide_rag_required
from app.rag.retriever import retrieve_relevant_chunks
from app.rag.evaluator import evaluate_retrieved_chunks
from app.rag.generator import generate_grounded_answer, generate_direct_answer


FALLBACK_MESSAGE = (
    "I could not find enough relevant information in the available mental health "
    "documents to answer that question safely."
)


def _model_name(model_size: str) -> str:
    return MODEL_CONFIGS.get(model_size, {}).get("model", model_size)


def _log_llm_call(
    db: Session,
    pipeline_run_id: int,
    step_name: str,
    model_size: str,
    prompt: str,
    response: str,
    status: str = "success",
    error_message: str | None = None,
) -> LLMCall:
    llm_call = LLMCall(
        pipeline_run_id=pipeline_run_id,
        step_name=step_name,
        provider="vllm",
        model_name=_model_name(model_size),
        prompt=prompt,
        response=response,
        status=status,
        error_message=error_message,
    )
    db.add(llm_call)
    db.commit()
    db.refresh(llm_call)
    return llm_call


def run_pipeline(
    user_query: str,
    conversation_history: str = "",
    snapshot_context: str = "",
    top_k: int = 5,
    db: Session | None = None,
    pipeline_run_id: int | None = None,
) -> dict:
    """
    Runs the full RAG pipeline and optionally logs each step to PostgreSQL.
    """

    result = {
        "user_query": user_query,
        "rewritten_query": user_query,
        "requires_rag": False,
        "rag_reason": "",
        "retrieved_chunks": [],
        "evaluation": None,
        "assistant_response": "",
        "response_type": "direct",
    }

    context_for_rewrite = snapshot_context or conversation_history

    try:
        rewritten_query = rewrite_query(user_query, context_for_rewrite)
        result["rewritten_query"] = rewritten_query

        if db and pipeline_run_id:
            rewrite_call = _log_llm_call(
                db=db,
                pipeline_run_id=pipeline_run_id,
                step_name="query_rewriter",
                model_size="0.8b",
                prompt=f"Original query: {user_query}\nSnapshot context: {context_for_rewrite}",
                response=rewritten_query,
            )
            db.add(
                QueryRewrite(
                    pipeline_run_id=pipeline_run_id,
                    llm_call_id=rewrite_call.id,
                    original_query=user_query,
                    rewritten_query=rewritten_query,
                )
            )
            db.commit()

        rag_decision = decide_rag_required(user_query)
        result["requires_rag"] = rag_decision["requires_rag"]
        result["rag_reason"] = rag_decision["reason"]

        if db and pipeline_run_id:
            rag_call = _log_llm_call(
                db=db,
                pipeline_run_id=pipeline_run_id,
                step_name="rag_orchestrator",
                model_size="0.8b",
                prompt=f"User query: {user_query}",
                response=str(rag_decision),
            )
            db.add(
                RAGDecision(
                    pipeline_run_id=pipeline_run_id,
                    llm_call_id=rag_call.id,
                    requires_rag=rag_decision["requires_rag"],
                    reason=rag_decision["reason"],
                )
            )
            db.commit()

        if not rag_decision["requires_rag"]:
            direct_answer = generate_direct_answer(user_query, context_for_rewrite)
            result["assistant_response"] = direct_answer
            result["response_type"] = "direct"

            if db and pipeline_run_id:
                final_call = _log_llm_call(
                    db=db,
                    pipeline_run_id=pipeline_run_id,
                    step_name="direct_generator",
                    model_size="4b",
                    prompt=f"User message: {user_query}\nSnapshot context: {context_for_rewrite}",
                    response=direct_answer,
                )
                db.add(
                    FinalResponse(
                        pipeline_run_id=pipeline_run_id,
                        llm_call_id=final_call.id,
                        response_type="direct",
                        content=direct_answer,
                    )
                )
                db.commit()

            return result

        retrieved_chunks = retrieve_relevant_chunks(rewritten_query, top_k=top_k)
        result["retrieved_chunks"] = retrieved_chunks

        evaluation = evaluate_retrieved_chunks(rewritten_query, retrieved_chunks)
        result["evaluation"] = evaluation

        if db and pipeline_run_id:
            _log_llm_call(
                db=db,
                pipeline_run_id=pipeline_run_id,
                step_name="chunk_evaluator",
                model_size="2b",
                prompt=f"Query: {rewritten_query}\nChunks: {len(retrieved_chunks)}",
                response=str(evaluation),
            )

        if not evaluation["is_relevant"]:
            result["assistant_response"] = FALLBACK_MESSAGE
            result["response_type"] = "fallback"

            if db and pipeline_run_id:
                db.add(
                    FinalResponse(
                        pipeline_run_id=pipeline_run_id,
                        llm_call_id=None,
                        response_type="fallback",
                        content=FALLBACK_MESSAGE,
                    )
                )
                db.commit()

            return result

        grounded_answer = generate_grounded_answer(
            user_query,
            evaluation["selected_chunks"],
        )
        result["assistant_response"] = grounded_answer
        result["response_type"] = "rag_grounded"

        if db and pipeline_run_id:
            final_call = _log_llm_call(
                db=db,
                pipeline_run_id=pipeline_run_id,
                step_name="final_generator",
                model_size="4b",
                prompt=f"User query: {user_query}\nChunks used: {len(evaluation['selected_chunks'])}",
                response=grounded_answer,
            )
            db.add(
                FinalResponse(
                    pipeline_run_id=pipeline_run_id,
                    llm_call_id=final_call.id,
                    response_type="rag_grounded",
                    content=grounded_answer,
                )
            )
            db.commit()

        return result

    except Exception as exc:
        if db and pipeline_run_id:
            _log_llm_call(
                db=db,
                pipeline_run_id=pipeline_run_id,
                step_name="pipeline_error",
                model_size="0.8b",
                prompt=f"User query: {user_query}",
                response="",
                status="failed",
                error_message=str(exc),
            )
            pipeline_run = db.query(PipelineRun).filter(
                PipelineRun.id == pipeline_run_id
            ).first()
            if pipeline_run:
                pipeline_run.status = "failed"
                pipeline_run.ended_at = datetime.now(timezone.utc)
                db.commit()
        raise


def finalize_pipeline_run(
    db: Session,
    pipeline_run_id: int,
    conversation_id: int,
    assistant_response: str,
    requires_rag: bool | None,
) -> Message:
    """
    Saves the assistant message and marks the pipeline run as completed.
    """

    assistant_message = Message(
        conversation_id=conversation_id,
        role="assistant",
        content=assistant_response,
    )
    db.add(assistant_message)

    pipeline_run = db.query(PipelineRun).filter(
        PipelineRun.id == pipeline_run_id
    ).first()

    if pipeline_run:
        pipeline_run.status = "completed"
        pipeline_run.requires_rag = requires_rag
        pipeline_run.ended_at = datetime.now(timezone.utc)

    db.commit()
    db.refresh(assistant_message)

    return assistant_message
