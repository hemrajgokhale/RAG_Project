
from app.database import (
    init_db,
    create_conversation,
    add_message,
    get_history
)

init_db()

conversation_id = "42bd816c-68ad-40d6-a509-d29a5320ddd8"

create_conversation(conversation_id)

add_message(
    conversation_id,
    "user",
    "What is the minimum loan amount?"
)

add_message(
    conversation_id,
    "assistant",
    "The minimum loan amount is Rs. 5,00,000."
)

history = get_history(conversation_id)

print("Conversation History:", history)
