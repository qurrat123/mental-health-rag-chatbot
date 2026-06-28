from app.database import SessionLocal
from app.models import User, Conversation, Message, PipelineRun

db = SessionLocal()

try:
    # 1. Create a user
    user = User(name="Test User")
    db.add(user)
    db.commit()
    db.refresh(user)

    # 2. Create a conversation for that user
    conversation = Conversation(
        user_id=user.id,
        title="Healthcare Test Chat"
    )
    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    # 3. Save a user message
    user_message = Message(
        conversation_id=conversation.id,
        role="user",
        content="What are the symptoms of diabetes?"
    )
    db.add(user_message)
    db.commit()
    db.refresh(user_message)

    # 4. Create a pipeline run for that message
    pipeline_run = PipelineRun(
        conversation_id=conversation.id,
        user_message_id=user_message.id,
        status="started"
    )
    db.add(pipeline_run)
    db.commit()
    db.refresh(pipeline_run)

    print("Test data inserted successfully.")
    print(f"User ID: {user.id}")
    print(f"Conversation ID: {conversation.id}")
    print(f"Message ID: {user_message.id}")
    print(f"Pipeline Run ID: {pipeline_run.id}")

except Exception as e:
    db.rollback()
    print("Error inserting test data:")
    print(e)

finally:
    db.close()