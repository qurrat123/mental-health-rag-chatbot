from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Boolean
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    conversations = relationship("Conversation", back_populates="user")


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    title = Column(String(200), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="conversations")
    messages = relationship("Message", back_populates="conversation")
    pipeline_runs = relationship("PipelineRun", back_populates="conversation")
    snapshot = relationship("ConversationSnapshot", back_populates="conversation", uselist=False)


class ConversationSnapshot(Base):
    __tablename__ = "conversation_snapshots"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False, unique=True)
    snapshot_text = Column(Text, nullable=False, default="")
    decisions_log = Column(Text, nullable=True, default="")
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    conversation = relationship("Conversation", back_populates="snapshot")


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
    role = Column(String(50), nullable=False)  # user / assistant / system
    content = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    conversation = relationship("Conversation", back_populates="messages")


class PipelineRun(Base):
    __tablename__ = "pipeline_runs"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
    user_message_id = Column(Integer, ForeignKey("messages.id"), nullable=False)
    status = Column(String(50), default="started")  # started / completed / failed
    requires_rag = Column(Boolean, nullable=True)
    started_at = Column(DateTime(timezone=True), server_default=func.now())
    ended_at = Column(DateTime(timezone=True), nullable=True)

    conversation = relationship("Conversation", back_populates="pipeline_runs")
class LLMCall(Base):
    __tablename__ = "llm_calls"

    id = Column(Integer, primary_key=True, index=True)
    pipeline_run_id = Column(Integer, ForeignKey("pipeline_runs.id"), nullable=False)

    step_name = Column(String(100), nullable=False)
    provider = Column(String(100), nullable=True)
    model_name = Column(String(100), nullable=True)

    prompt = Column(Text, nullable=False)
    response = Column(Text, nullable=True)

    status = Column(String(50), default="success")
    error_message = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
class QueryRewrite(Base):
    __tablename__ = "query_rewrites"

    id = Column(Integer, primary_key=True, index=True)
    pipeline_run_id = Column(Integer, ForeignKey("pipeline_runs.id"), nullable=False)
    llm_call_id = Column(Integer, ForeignKey("llm_calls.id"), nullable=True)

    original_query = Column(Text, nullable=False)
    rewritten_query = Column(Text, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())


class RAGDecision(Base):
    __tablename__ = "rag_decisions"

    id = Column(Integer, primary_key=True, index=True)
    pipeline_run_id = Column(Integer, ForeignKey("pipeline_runs.id"), nullable=False)
    llm_call_id = Column(Integer, ForeignKey("llm_calls.id"), nullable=True)

    requires_rag = Column(Boolean, nullable=False)
    reason = Column(Text, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now())


class FinalResponse(Base):
    __tablename__ = "final_responses"

    id = Column(Integer, primary_key=True, index=True)
    pipeline_run_id = Column(Integer, ForeignKey("pipeline_runs.id"), nullable=False)
    llm_call_id = Column(Integer, ForeignKey("llm_calls.id"), nullable=True)

    response_type = Column(String(50), nullable=False)
    content = Column(Text, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now())    


