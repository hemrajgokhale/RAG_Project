
from app.database import (
    init_db,
    create_conversation,
    add_message,
    get_history,
    get_conversation,
    get_all_conversations,
    clear_history
)

# Initialize SQLite database
init_db()
