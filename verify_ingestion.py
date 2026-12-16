
from collections import Counter
from vector_store import get_vector_store

vector_store = get_vector_store()

data = vector_store._collection.get(
    where={"document_id": "2025"},
    include=["metadatas"]
)

metadatas = data["metadatas"]

print("Total stored chunks:", len(metadatas))

print("\nContent type distribution:")
for content_type, count in Counter(
    item.get("content_type", "missing") for item in metadatas
).items():
    print(f"{content_type}: {count}")

print("\nSection distribution:")
for section, count in Counter(
    item.get("section", "missing") for item in metadatas
).most_common():
    print(f"{section}: {count}")

print("\nSample reference metadata:")
for metadata in metadatas:
    if metadata.get("content_type") == "reference":
        print(metadata)
        break

print("\nSample research metadata:")
for metadata in metadatas:
    if metadata.get("content_type") != "reference":
        print(metadata)
        break
