from app.database import SessionLocal
from app.models import (
    User,
    Conversation,
    Message,
    PipelineRun,
    LLMCall,
    QueryRewrite,
    RAGDecision,
    FinalResponse,
)

db = SessionLocal()

try:
    # 1. Create a test user
    user = User(name="Pipeline Test User")
    db.add(user)
    db.commit()
    db.refresh(user)

    # 2. Create a conversation for the user
    conversation = Conversation(
        user_id=user.id,
        title="RAG Pipeline Logging Test"
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    # 3. Save the user's original message
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content="What are the symptoms of diabetes?"
    )
    db.add(user_message)
    db.commit()
    db.refresh(user_message)

    # 4. Create one pipeline run for this user query
    pipeline_run = PipelineRun(
        conversation_id=conversation.id,
        user_message_id=user_message.id,
        status="started",
        requires_rag=None
    )
    db.add(pipeline_run)
    db.commit()
    db.refresh(pipeline_run)

    # 5. Log LLM Call 1: Query Rewriter
    rewrite_llm_call = LLMCall(
        pipeline_run_id=pipeline_run.id,
        step_name="query_rewriter",
        provider="test_provider",
        model_name="test_model",
        prompt="Rewrite the user query using conversation history.",
        response="What are the common symptoms of diabetes?",
        status="success"
    )
    db.add(rewrite_llm_call)
    db.commit()
    db.refresh(rewrite_llm_call)

    # 6. Save the rewritten query
    query_rewrite = QueryRewrite(
        pipeline_run_id=pipeline_run.id,
        llm_call_id=rewrite_llm_call.id,
        original_query=user_message.content,
        rewritten_query="What are the common symptoms of diabetes?"
    )
    db.add(query_rewrite)
    db.commit()
    db.refresh(query_rewrite)

    # 7. Log LLM Call 2: RAG Orchestrator
    rag_decision_llm_call = LLMCall(
        pipeline_run_id=pipeline_run.id,
        step_name="rag_orchestrator",
        provider="test_provider",
        model_name="test_model",
        prompt="Decide whether this query requires RAG.",
        response="RAG is required because the query asks for healthcare knowledge.",
        status="success"
    )
    db.add(rag_decision_llm_call)
    db.commit()
    db.refresh(rag_decision_llm_call)

    # 8. Save the RAG decision
    rag_decision = RAGDecision(
        pipeline_run_id=pipeline_run.id,
        llm_call_id=rag_decision_llm_call.id,
        requires_rag=True,
        reason="The query asks for healthcare-specific information, so document retrieval is needed."
    )
    db.add(rag_decision)
    db.commit()
    db.refresh(rag_decision)

    # 9. Log LLM Call 3: Final Generator
    final_llm_call = LLMCall(
        pipeline_run_id=pipeline_run.id,
        step_name="final_generator",
        provider="test_provider",
        model_name="test_model",
        prompt="Generate the final answer using retrieved healthcare documents.",
        response="Common symptoms of diabetes include frequent urination, increased thirst, tiredness, and blurred vision.",
        status="success"
    )
    db.add(final_llm_call)
    db.commit()
    db.refresh(final_llm_call)

    # 10. Save the final response
    final_response = FinalResponse(
        pipeline_run_id=pipeline_run.id,
        llm_call_id=final_llm_call.id,
        response_type="rag_grounded",
        content="Common symptoms of diabetes include frequent urination, increased thirst, tiredness, and blurred vision."
    )
    db.add(final_response)
    db.commit()
    db.refresh(final_response)

    # 11. Save assistant message in conversation memory
    assistant_message = Message(
        conversation_id=conversation.id,
        role="assistant",
        content=final_response.content
    )
    db.add(assistant_message)

    # 12. Mark pipeline as completed
    pipeline_run.status = "completed"
    pipeline_run.requires_rag = True

    db.commit()

    print("Pipeline logs inserted successfully.")
    print(f"User ID: {user.id}")
    print(f"Conversation ID: {conversation.id}")
    print(f"User Message ID: {user_message.id}")
    print(f"Pipeline Run ID: {pipeline_run.id}")
    print(f"Query Rewrite ID: {query_rewrite.id}")
    print(f"RAG Decision ID: {rag_decision.id}")
    print(f"Final Response ID: {final_response.id}")

except Exception as e:
    db.rollback()
    print("Error inserting pipeline logs:")
    print(e)

finally:
    db.close()