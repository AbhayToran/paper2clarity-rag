# Paper2Clarity
### Understand Research Papers. Explore Ideas. Extract Knowledge.

**Paper2Clarity** is an AI-powered research paper understanding system built using **Retrieval-Augmented Generation (RAG)**. It helps students and researchers explore academic papers through context-aware question answering, structured research analysis and evidence-grounded responses.

Instead of treating a research paper as ordinary text, Paper2Clarity processes its content, retrieves relevant passages using hybrid search, and uses a Large Language Model (LLM) to generate answers grounded in the uploaded document.

---

## Overview

Understanding research papers often requires navigating complex terminology, mathematical explanations, experimental methodologies, datasets and technical findings.

Paper2Clarity addresses this challenge by providing an interactive research workspace where users can:

- Upload and process research papers in PDF format.
- Ask questions about the contents of a paper.
- Retrieve relevant passages using semantic and keyword-based search.
- Explore research objectives, methodologies, algorithms and experimental findings.
- Receive contextual answers with page-level source references.
- Manage multiple research papers through a centralized library.

The system is designed to prioritize **context relevance, traceability and evidence-grounded generation** rather than relying solely on the language model's pretrained knowledge.

---

## Key Features

### 1. Research Paper Ingestion
- Extracts structured content from academic PDFs using **Docling**.
- Processes extracted content into manageable text chunks.
- Generates vector embeddings for semantic retrieval.
- Stores document chunks and associated metadata in ChromaDB.
- Maintains document-specific identification for multi-paper support.

### 2. Hybrid Information Retrieval
Combines multiple retrieval techniques to identify relevant research passages:

- **Dense Semantic Retrieval:** Finds passages based on contextual meaning using BAAI BGE embeddings.
- **BM25 Keyword Retrieval:** Identifies passages based on lexical and keyword relevance.
- **Weighted Reciprocal Rank Fusion (RRF):** Combines ranked results from multiple retrieval strategies.
- **Facet-Based Retrieval:** Supports broad research questions by considering aspects such as objectives, datasets, methodology, algorithms and experimental results.
- **Redundancy Reduction:** Helps avoid repeatedly selecting similar passages.

### 3. Context-Aware Answer Generation
- Uses an LLM accessed through OpenRouter.
- Generates answers using retrieved research-paper passages.
- Follows evidence-grounding instructions to reduce unsupported claims.
- Preserves technical terminology, numerical values and experimental details when supported by the retrieved context.
- Identifies information that is not available in the supplied passages.

### 4. Source Attribution
- Includes page-level references in generated answers.
- Connects factual explanations to retrieved passages.
- Helps users trace answers back to the original research paper.

### 5. Interactive Research Workspace
Built with Streamlit, the application provides:

- PDF upload and ingestion.
- Document-specific conversations.
- Multi-paper library management.
- Research paper overview.
- Structured paper summaries.
- Findings and contributions exploration.
- Research insights.

---

## System Architecture

```mermaid
flowchart TD
    A["Research Paper PDF"] --> B["Docling Document Extraction"]
    B --> C["Text Processing and Chunking"]
    C --> D["Metadata Enrichment"]
    D --> E["Embedding Generation"]
    E --> F[("ChromaDB Vector Store")]

    G["User Question"] --> H["Query Processing"]
    H --> I["Dense Semantic Retrieval"]
    H --> J["BM25 Keyword Retrieval"]

    F --> I
    I --> K["Weighted RRF Fusion"]
    J --> K

    K --> L["Relevant Passage Selection"]
    L --> M["Context Preparation"]
    M --> N["LLM via OpenRouter"]
    N --> O["Grounded Answer"]
    O --> P["Page-Level Source References"]

    Q["Streamlit Research Interface"] --> A
    Q --> G
    P --> Q
```

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming Language | Python | Application and RAG implementation |
| Frontend | Streamlit | Interactive research workspace |
| Document Processing | Docling | Academic PDF content extraction |
| LLM Integration | LangChain | LLM orchestration and integration |
| Embedding Model | BAAI/bge-small-en-v1.5 | Semantic vector representation |
| Vector Database | ChromaDB | Embedding and document storage |
| Keyword Retrieval | BM25 | Lexical information retrieval |
| Retrieval Fusion | Weighted RRF | Combining retrieval rankings |
| LLM Provider | OpenRouter | Access to supported language models |
| Configuration | python-dotenv | Environment-based configuration |

---

## RAG Pipeline

Paper2Clarity follows a document ingestion and retrieval-generation workflow.

### Phase 1: Document Ingestion

1. The user uploads an academic research paper in PDF format.
2. Docling extracts the document content and structure.
3. Extracted content is processed into text chunks.
4. Metadata is associated with the chunks.
5. The embedding model converts chunks into vector representations.
6. Chunks, embeddings and metadata are stored in ChromaDB.

### Phase 2: Query Processing and Retrieval

1. The user submits a natural-language question.
2. The retrieval module processes the query.
3. Dense semantic retrieval finds contextually relevant passages.
4. BM25 identifies keyword-relevant passages.
5. Weighted Reciprocal Rank Fusion combines the retrieval rankings.
6. The system selects relevant passages for answer generation.

### Phase 3: Answer Generation

1. Retrieved passages are prepared as contextual evidence.
2. The question and retrieved context are passed to the LLM.
3. The LLM generates an answer following evidence-grounding instructions.
4. Relevant page references are included where page metadata is available.
5. The response is displayed in the Streamlit interface.

---

## Project Structure

```text
Paper2Clarity/
│
├── app.py                  # Streamlit application
│
├── ingest.py               # PDF ingestion and document processing
├── retrieve.py             # Hybrid retrieval and passage selection
├── generator.py            # Context preparation and LLM answer generation
├── embedding.py            # Embedding model configuration
├── vector_store.py         # ChromaDB integration
│
├── requirements.txt        # Python dependencies
├── .gitignore              # Excluded files and sensitive data
│
├── data/                   # Local document storage
├── chroma_db/              # Local vector database
├── .streamlit/              # Local Streamlit configuration
├── venv/                   # Python virtual environment
│
└── README.md
```

*Note: Local data, vector database files, virtual environments and secrets are excluded from the GitHub repository through `.gitignore`.*

---

## Getting Started

### Prerequisites

- Python 3.10
- Git
- An OpenRouter API key
- Internet connectivity for accessing the configured LLM provider

### 1. Clone the Repository

```bash
git clone https://github.com/AbhayToran/paper2clarity-rag.git
cd paper2clarity-rag
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

```env
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=your_configured_openrouter_model
```

Replace the placeholder values with your own OpenRouter credentials and configured model identifier.

**Security:** Never commit your `.env` file or expose API keys in source code, screenshots or public repositories.

### 5. Run the Application

```bash
streamlit run app.py
```

The application will start locally. Open the URL displayed in your terminal, usually:

```text
http://localhost:8501
```

### 6. Start Exploring

1. Upload a research paper in PDF format.
2. Allow the document ingestion process to complete.
3. Select the uploaded paper.
4. Ask questions about its objectives, methodology, datasets, algorithms or results.
5. Explore the generated explanations and source references.

---

## Engineering Considerations

### Evidence-Grounded Generation

The generator is instructed to use retrieved passages as its evidence, preserve technical details and identify missing information rather than inventing unsupported paper-specific facts.

### Hybrid Retrieval

Combining semantic and lexical retrieval helps address different query types. Semantic retrieval focuses on contextual similarity, while BM25 provides keyword-based matching. RRF combines their ranked results.

### Document Isolation

Document identifiers are used during retrieval to distinguish the content associated with individual research papers.

### Local Data Management

PDFs, vector database data, local databases, environment variables and other private artifacts are maintained locally and excluded from version control.

---

## Current Development Status

**Phase 1 — Core RAG Application**

- [x] Research PDF ingestion using Docling
- [x] Text chunking and metadata processing
- [x] BGE embedding integration
- [x] ChromaDB vector storage
- [x] Dense semantic retrieval
- [x] BM25 keyword retrieval
- [x] Weighted Reciprocal Rank Fusion
- [x] Facet-based retrieval for broad questions
- [x] LLM-based answer generation
- [x] Page-level source references
- [x] Streamlit research interface
- [x] Multi-paper library and document-specific chat

**Phase 2 — Planned Improvements**

- [ ] Systematic retrieval evaluation using Recall@K, MRR and nDCG
- [ ] Answer faithfulness and citation accuracy evaluation
- [ ] Retrieval strategy optimization and benchmarking
- [ ] Improved methodology and results coverage for broad queries
- [ ] Enhanced user experience and research visualization
- [ ] Deployment and production-readiness improvements

*Phase 2 items are planned improvements, not currently completed features.*

---

## Limitations

- Answer quality depends on document extraction, retrieval relevance and the selected LLM.
- The LLM can still produce incorrect interpretations despite evidence-grounding instructions.
- Page-level citations depend on the availability and correctness of extracted page metadata.
- Broad questions may require more retrieved passages to cover all relevant research-paper sections.
- Retrieval performance has not yet been established through a comprehensive benchmark.

---

## Future Direction

The long-term objective is to evolve Paper2Clarity into a reliable research-assistance platform with stronger retrieval evaluation, improved evidence traceability and a refined user experience.

The focus is not simply to generate answers from research papers, but to make technical research easier to navigate, understand and investigate.

---

## Author

**Abhay Toran**

- LinkedIn: [linkedin.com/in/abhaytoran](https://www.linkedin.com/in/abhaytoran)
- GitHub: [github.com/AbhayToran](https://github.com/AbhayToran)
- Email: [toranabhay50@gmail.com](mailto:toranabhay50@gmail.com)

---

## License

No open-source license has been added yet. Unless a license is added, standard copyright applies and others do not automatically receive permission to reuse, modify or distribute this project.

---

**Paper2Clarity — Making Research Easier to Understand.**