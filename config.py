import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError(
        "GOOGLE_API_KEY not found in .env file"
    )

CHAT_MODEL = "gemini-2.5-flash"

EMBEDDING_MODEL = "gemini-embedding-2-preview"

CHUNK_SIZE = 2000

CHUNK_OVERLAP = 100

TOP_K = 4