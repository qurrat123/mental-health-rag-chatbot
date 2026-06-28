from sqlalchemy.orm import Session

from app.models import Message, ConversationSnapshot

MAX_SNAPSHOT_MESSAGES = 10


def format_recent_messages(messages: list[Message]) -> str:
    if not messages:
        return "No recent messages yet."

    lines = []
    for message in messages:
        lines.append(f"{message.role}: {message.content}")

    return "\n".join(lines)


def format_decision_entry(
    user_query: str,
    rewritten_query: str,
    requires_rag: bool,
    response_type: str,
) -> str:
    rag_label = "RAG required" if requires_rag else "No RAG"
    return (
        f'- Query: "{user_query}" | rewritten: "{rewritten_query}" | '
        f"decision: {rag_label} | response: {response_type}"
    )


def build_snapshot_prompt(
    previous_snapshot: str,
    recent_messages: list[Message],
    decisions_log: str,
) -> str:
    """
    Builds the conversation snapshot prompt passed into the RAG pipeline.
    Contains previous snapshot + up to 10 recent messages + decisions so far.
    """

    previous_block = previous_snapshot.strip() or "No previous snapshot yet."
    messages_block = format_recent_messages(recent_messages)
    decisions_block = decisions_log.strip() or "No pipeline decisions yet."

    return f"""=== PREVIOUS SNAPSHOT ===
{previous_block}

=== RECENT MESSAGES (last up to {MAX_SNAPSHOT_MESSAGES}) ===
{messages_block}

=== DECISIONS SO FAR ===
{decisions_block}
"""


def get_recent_messages(db: Session, conversation_id: int, limit: int = MAX_SNAPSHOT_MESSAGES) -> list[Message]:
    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )
    messages.reverse()
    return messages


def get_or_create_snapshot(db: Session, conversation_id: int) -> ConversationSnapshot:
    snapshot = (
        db.query(ConversationSnapshot)
        .filter(ConversationSnapshot.conversation_id == conversation_id)
        .first()
    )

    if snapshot:
        return snapshot

    snapshot = ConversationSnapshot(
        conversation_id=conversation_id,
        snapshot_text="",
        decisions_log="",
    )
    db.add(snapshot)
    db.commit()
    db.refresh(snapshot)
    return snapshot


def load_snapshot_context(db: Session, conversation_id: int) -> str:
    snapshot = get_or_create_snapshot(db, conversation_id)
    recent_messages = get_recent_messages(db, conversation_id)

    return build_snapshot_prompt(
        previous_snapshot=snapshot.snapshot_text,
        recent_messages=recent_messages,
        decisions_log=snapshot.decisions_log,
    )


def update_snapshot_after_pipeline(
    db: Session,
    conversation_id: int,
    user_query: str,
    rewritten_query: str,
    requires_rag: bool,
    response_type: str,
    assistant_response: str,
) -> ConversationSnapshot:
    """
    Rolls the current turn into the stored snapshot for the next turn.
    The current snapshot becomes the previous snapshot next time.
    """

    snapshot = get_or_create_snapshot(db, conversation_id)
    recent_messages = get_recent_messages(db, conversation_id)

    new_decision = format_decision_entry(
        user_query=user_query,
        rewritten_query=rewritten_query,
        requires_rag=requires_rag,
        response_type=response_type,
    )

    if snapshot.decisions_log:
        snapshot.decisions_log = f"{snapshot.decisions_log}\n{new_decision}"
    else:
        snapshot.decisions_log = new_decision

    summary_lines = [
        f"Latest user topic: {user_query}",
        f"Latest rewritten query: {rewritten_query}",
        f"Latest decision: {'RAG required' if requires_rag else 'No RAG'}",
        f"Latest response type: {response_type}",
        f"Latest assistant answer: {assistant_response[:300]}",
    ]

    if recent_messages:
        summary_lines.append(
            f"Recent message count in snapshot window: {len(recent_messages)}"
        )

    snapshot.snapshot_text = "\n".join(summary_lines)
    db.commit()
    db.refresh(snapshot)
    return snapshot
