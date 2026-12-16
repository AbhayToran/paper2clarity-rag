
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma

from embedding import get_embedding_model

load_dotenv()

PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIR",
    "./chroma_db"
)

COLLECTION_NAME = os.getenv(
    "COLLECTION_NAME",
    "paper2clarity"
)


def get_vector_store():
    embedding_model = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=PERSIST_DIRECTORY,
    )

    return vector_store
