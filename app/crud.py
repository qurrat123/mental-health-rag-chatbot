from sqlalchemy.orm import Session

from app.models import User, Conversation, Message


def get_or_create_user(db: Session, user_name: str) -> User:
    user = db.query(User).filter(User.name == user_name).first()

    if user:
        return user

    user = User(name=user_name)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_or_create_conversation(
    db: Session,
    user_id: int,
    conversation_id: int | None = None,
    title: str | None = None,
) -> Conversation:
    if conversation_id:
        conversation = db.query(Conversation).filter(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        ).first()

        if conversation:
            return conversation

    conversation = Conversation(
        user_id=user_id,
        title=title or "Mental Health Chat",
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return conversation


def save_message(db: Session, conversation_id: int, role: str, content: str) -> Message:
    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
    )
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


def get_conversation_history(db: Session, conversation_id: int, limit: int = 10) -> str:
    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc())
        .limit(limit)
        .all()
    )

    if not messages:
        return ""

    messages.reverse()

    history_lines = []
    for message in messages:
        history_lines.append(f"{message.role}: {message.content}")

    return "\n".join(history_lines)
