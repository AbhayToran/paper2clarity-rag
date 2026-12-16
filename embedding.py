
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

def get_embedding_model():
    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    return embeddings


if __name__ == "__main__":
    embedding_model = get_embedding_model()

    test_text = (
        "Solar power forecasting uses weather data "
        "to predict photovoltaic power generation."
    )

    vector = embedding_model.embed_query(test_text)

    print("Embedding model:", MODEL_NAME)
    print("Vector dimensions:", len(vector))
    print("First 10 vector values:", vector[:10])
    print("Embedding test successful!")
