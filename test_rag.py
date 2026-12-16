
from retrieve import retrieve_chunks
from generator import generate_answer


def main():
    document_id = "2025"

    question = input("\nAsk a question about the research paper: ").strip()

    if not question:
        print("Please enter a question.")
        return

    try:
        print("\nRetrieving relevant passages...")

        retrieved_chunks = retrieve_chunks(
            question=question,
            document_id=document_id,
            top_k=5,
        )

        print(f"Retrieved {len(retrieved_chunks)} passages.")

        print("\nGenerating answer...")

        answer = generate_answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        print("\n" + "=" * 60)
        print("PAPER2CLARITY ANSWER")
        print("=" * 60)
        print(answer)

    except Exception as error:
        print(f"\nRAG pipeline failed: {error}")


if __name__ == "__main__":
    main()
