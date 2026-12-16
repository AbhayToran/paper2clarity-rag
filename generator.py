
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


# ==========================================================
# 1. LLM CONFIGURATION
# ==========================================================

def get_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    model = os.getenv("OPENROUTER_MODEL")

    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is missing.")

    if not model:
        raise ValueError("OPENROUTER_MODEL is missing.")

    return ChatOpenAI(
        model=model,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.2,
    )


# ==========================================================
# 2. CONTEXT PREPARATION
# ==========================================================

def prepare_context(retrieved_chunks):

    context_parts = []

    for rank, (doc, score) in enumerate(
        retrieved_chunks,
        start=1,
    ):

        metadata = doc.metadata or {}

        section = metadata.get("section", "Unknown")
        page = metadata.get("page_number", "Unknown")
        chunk_id = metadata.get("chunk_index", "Unknown")

        context_parts.append(
            f"""
[SOURCE {rank}]

Section: {section}
Page: {page}
Chunk ID: {chunk_id}
Retrieval Score: {score:.5f}

Passage:
{doc.page_content.strip()}
"""
        )

    return "\n\n".join(context_parts)


# ==========================================================
# 3. ANSWER GENERATION
# ==========================================================

def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return (
            "I couldn't find sufficient relevant information "
            "in the uploaded research paper to answer this question."
        )

    context = prepare_context(retrieved_chunks)

    prompt = f"""
You are Paper2Clarity, an AI research-paper understanding assistant.

Your task is to help students understand the uploaded research paper
accurately and clearly.

STRICT EVIDENCE RULES:

1. Use only the information provided in the research-paper passages.
2. Never invent datasets, numerical values, algorithms, results,
   experimental settings, or conclusions.
3. Do not treat a retrieval score as evidence that a claim is true.
4. If information is missing, explicitly identify what is not
   available in the supplied passages.
5. If different passages provide complementary information,
   combine them carefully without changing their meaning.
6. Do not introduce outside facts as if they came from the paper.

ANSWERING INSTRUCTIONS:

1. Understand what the question specifically asks.
2. Identify the relevant evidence across all supplied passages.
3. Remove repetition while preserving important details.
4. Explain technical concepts in student-friendly language.
5. Preserve technical terminology, model names, equations,
   numerical values, units, and experimental details.
6. Explain relationships between methodology, experiments,
   and findings only when supported by the passages.
7. Do not add unnecessary introductions or generic statements.

ANSWER STRUCTURE:

Choose a structure appropriate to the question.

For a methodology question:
- Main approach
- Important steps or components
- How the proposed method works
- Relevant technical details

For a dataset question:
- Dataset source
- Variables or features
- Collection period and sampling details, if available
- Dataset size, if available

For a results question:
- Main experimental findings
- Numerical results and evaluation metrics
- Comparisons with other methods, if available
- What the results demonstrate

For a conclusion question:
- Main conclusions
- Contributions supported by the passages
- Limitations or future work, if mentioned

For a general question:
- Give a coherent explanation using relevant evidence.

CITATIONS:

1. Cite factual claims using the page number provided in each source.
2. Use the format [Page X].
3. When multiple pages support a claim, cite them together.
4. Never invent page numbers.
5. If the page is Unknown, do not create a page citation.

RESEARCH-PAPER CONTEXT:

{context}

USER QUESTION:

{question}

Generate an accurate, informative, well-organized answer.
"""

    llm = get_llm()

    response = llm.invoke(prompt)

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            str(item.get("text", item))
            if isinstance(item, dict)
            else str(item)
            for item in answer
        )

    # Validate the generated response
    answer = str(answer).strip()

    if not answer:
        raise ValueError("The LLM returned an empty response.")

    return answer
