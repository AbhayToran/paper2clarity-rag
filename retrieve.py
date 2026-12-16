
import re
from collections import defaultdict

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from vector_store import get_vector_store


# ============================================================
# 1. CONFIGURATION
# ============================================================

RRF_K = 60

MIN_CANDIDATE_POOL = 20
CANDIDATE_MULTIPLIER = 8
MAX_QUERY_RESULTS = 40

ORIGINAL_QUERY_WEIGHT = 1.50
FACET_QUERY_WEIGHT = 1.00

MIN_CONTENT_WORDS = 12
MIN_UNIQUE_TOKEN_RATIO = 0.20

# Final selection weights.
# These are ranking weights, not probabilities.
GLOBAL_RELEVANCE_WEIGHT = 0.35
FACET_RELEVANCE_WEIGHT = 0.45
CONTENT_QUALITY_WEIGHT = 0.20

# Avoid repeatedly selecting passages that say almost
# exactly the same thing.
MAX_CONTENT_SIMILARITY = 0.85

ADMINISTRATIVE_PATTERNS = (
    r"\bthe authors declare\b",
    r"\bauthor contributions?\b",
    r"\bcorresponding author\b",
    r"\bcompeting interests?\b",
    r"\bconflict of interest\b",
    r"\bno conflict of interest\b",
    r"\bpublished online\b",
    r"\breceived:\s*\d",
    r"\baccepted:\s*\d",
    r"\bcheck for updates\b",
    r"\bcreative commons\b",
    r"\bdata availability\b",
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "of", "to", "in", "on",
    "for", "with", "by", "from", "at", "as", "and",
    "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "it", "its", "their", "they",
    "we", "our", "you", "your", "i", "me", "my",
    "what", "which", "who", "whom", "when", "where",
    "why", "how", "can", "could", "would", "should",
    "do", "does", "did", "have", "has", "had",
    "paper", "research", "study", "article",
    "please", "explain", "describe", "tell", "give",
    "show", "summarize", "summary", "summarise",
    "used", "use", "using", "about", "based",
}

# ============================================================
# FACET EVIDENCE CONFIGURATION
# ============================================================

FACET_EVIDENCE_TERMS = {
    "objective": {
        "objective", "aim", "purpose", "proposes",
        "proposed", "develop", "introduces",
        "design", "framework", "contribution",
        "forecasting", "prediction",
    },

    "problem": {
        "problem", "challenge", "limitation",
        "limitations", "drawback", "gap",
        "difficulties", "uncertainty",
        "nonstationary", "non-stationary",
        "fluctuation", "variability",
    },

    "dataset": {
        "dataset", "datasets", "dkasc",
        "database", "collected", "collection",
        "source", "sampling", "sample",
        "observations", "irradiance",
        "meteorological", "temperature",
        "wind", "location", "recorded",
        "measurements", "generation",
    },

    "methodology": {
        "methodology", "workflow", "framework",
        "architecture", "preprocessing",
        "decomposition", "reconstruction",
        "integration", "pipeline", "procedure",
        "fusion", "stages", "steps",
    },

    "algorithms": {
        "algorithm", "algorithms", "eemd",
        "lstm", "xgboost", "snake",
        "optimizer", "optimization",
        "entropy", "regression",
        "neural", "network",
    },

    "results": {
        "results", "rmse", "mae", "mape",
        "accuracy", "improvement", "reduction",
        "performance", "comparison",
        "outperforms", "experimental",
        "error", "errors",
    },

    "conclusion": {
        "conclusion", "concludes", "demonstrates",
        "findings", "effective", "effectiveness",
        "outperforms", "advantages",
        "limitations", "future", "potential",
        "significant", "superior",
    },
}

# ============================================================
# 2. TEXT PROCESSING
# ============================================================

def tokenize(text):
    """Tokenize text while preserving technical expressions."""

    return re.findall(
        r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*",
        str(text).lower(),
    )


def informative_tokens(text):
    """Remove common words that contribute little to retrieval."""

    return [
        token
        for token in tokenize(text)
        if token not in STOPWORDS and len(token) > 1
    ]


def normalize_text(text):
    return re.sub(
        r"\s+",
        " ",
        str(text).lower(),
    ).strip()


def chunk_key(document):
    """Identify a chunk uniquely within a document."""

    metadata = document.metadata

    return (
        metadata.get("document_id"),
        metadata.get("chunk_index"),
    )


def word_count(text):
    return len(tokenize(text))


def token_overlap(query_tokens, document_tokens):
    """
    Calculate the proportion of informative query terms
    represented in a candidate passage.

    This is a lexical signal, not a semantic similarity score.
    """

    query_set = set(query_tokens)
    document_set = set(document_tokens)

    if not query_set:
        return 0.0

    return len(query_set & document_set) / len(query_set)


def content_similarity(document_a, document_b):
    """Calculate token-set Jaccard similarity between passages."""

    tokens_a = set(informative_tokens(document_a.page_content))
    tokens_b = set(informative_tokens(document_b.page_content))

    if not tokens_a or not tokens_b:
        return 0.0

    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


# ============================================================
# 3. QUERY CLASSIFICATION
# ============================================================

def is_reference_query(question):
    reference_terms = (
        "references",
        "bibliography",
        "works cited",
        "literature cited",
        "list of citations",
        "citation list",
        "reference list",
    )

    question_lower = question.lower()

    return any(
        term in question_lower
        for term in reference_terms
    )


def is_broad_query(question):
    """
    Identify questions that require evidence from
    multiple aspects of a research paper.
    """

    patterns = (
        r"\bsummar(y|ize|ise)\b",
        r"\boverview\b",
        r"\bwhole paper\b",
        r"\bentire paper\b",
        r"\bthis paper about\b",
        r"\bexplain the paper\b",
        r"\bmain contributions\b",
        r"\bkey findings\b",
        r"\bmajor findings\b",
        r"\bdescribe the paper\b",
        r"\bcomplete research\b",
        r"\bfull research\b",
        r"\bmain objective\b",
        r"\bmain aim\b",
        r"\bcomplete methodology\b",
        r"\bfrom beginning to end\b",
        r"\bcovering\b.*\b(dataset|methodology|results|conclusion)",
    )

    question_lower = question.lower()

    return any(
        re.search(pattern, question_lower)
        for pattern in patterns
    )


# ============================================================
# 4. CONTENT QUALITY
# ============================================================

def is_low_information(document):
    """
    Reject empty, extremely short, or repetitive passages.
    """

    text = document.page_content.strip()

    if not text:
        return True

    tokens = tokenize(text)

    if len(tokens) < MIN_CONTENT_WORDS:
        return True

    unique_ratio = len(set(tokens)) / len(tokens)

    if unique_ratio < MIN_UNIQUE_TOKEN_RATIO:
        return True

    if len(text) < 65 and text.count(".") == 0:
        return True

    return False


def administrative_penalty(document):
    """
    Penalize administrative passages without automatically
    deleting them from all possible searches.
    """

    text = normalize_text(document.page_content)

    for pattern in ADMINISTRATIVE_PATTERNS:
        if re.search(pattern, text):
            return 0.25

    return 1.0


def content_quality_score(document):
    """
    Generic content-quality score.

    Rewards useful passage length and lexical diversity.
    Penalizes administrative content.
    """

    text = document.page_content.strip()
    tokens = tokenize(text)

    if not tokens:
        return 0.0

    unique_ratio = len(set(tokens)) / len(tokens)

    # Length score saturates to avoid automatically favoring
    # very long passages.
    length_score = min(len(tokens) / 100, 1.0)

    diversity_score = min(unique_ratio / 0.65, 1.0)

    quality = (
        0.50 * length_score
        + 0.50 * diversity_score
    )

    return quality * administrative_penalty(document)


def filter_research_documents(documents):
    """Remove references, empty chunks, and duplicate chunks."""

    filtered = []
    seen = set()

    for document in documents:

        if document.metadata.get("content_type") == "reference":
            continue

        if is_low_information(document):
            continue

        key = chunk_key(document)

        if key in seen:
            continue

        seen.add(key)
        filtered.append(document)

    return filtered


# ============================================================
# 5. QUERY FACETS
# ============================================================

def get_summary_facets():
    """
    Independent search queries for the main aspects
    of a research paper.

    These are not tied to specific section names.
    """

    return {
        "objective": (
            "main research objective aim purpose proposed contribution "
            "what this research proposes to achieve"
        ),

        "problem": (
            "research problem motivation research gap "
            "existing challenges limitations of previous approaches"
        ),

        "dataset": (
            "dataset data source origin collection period "
            "observations variables input features"
        ),

        "methodology": (
            "proposed methodology approach framework architecture "
            "preprocessing decomposition reconstruction workflow"
        ),

        "algorithms": (
            "key algorithms models techniques components "
            "roles of each model algorithm selection"
        ),

        "results": (
            "experimental results findings performance "
            "RMSE MAE accuracy comparison quantitative improvements"
        ),

        "conclusion": (
            "main findings conclusion contributions implications "
            "limitations future research directions"
        ),
    }


# ============================================================
# 6. DEBUGGING
# ============================================================

def debug_results(stage_name, results, limit=5):

    print(f"\n========== {stage_name} ==========")

    for rank, item in enumerate(results[:limit], start=1):

        if isinstance(item, tuple):
            document, score = item
        else:
            document, score = item, None

        score_text = (
            f" | Score: {float(score):.6f}"
            if score is not None
            else ""
        )

        metadata = document.metadata

        print(
            f"\nRank: {rank} | "
            f"Chunk: {metadata.get('chunk_index')} | "
            f"Section: {metadata.get('section')} | "
            f"Page: {metadata.get('page_number')}"
            f"{score_text}"
        )

        print(
            document.page_content[:300].replace("\n", " ")
        )


# ============================================================
# 7. DENSE RETRIEVAL
# ============================================================

def run_dense_retrieval(
    vector_store,
    query,
    document_id,
    candidate_pool,
):
    """Semantic retrieval restricted to the selected document."""

    results = vector_store.similarity_search(
        query=query,
        k=candidate_pool,
        filter={
            "document_id": document_id,
        },
    )

    return [
        document
        for document in results
        if document.metadata.get("content_type") != "reference"
    ]


# ============================================================
# 8. BM25 RETRIEVAL
# ============================================================

def run_bm25_retrieval(
    documents,
    bm25,
    query,
    candidate_pool,
):
    """Keyword retrieval with zero-score results excluded."""

    query_tokens = informative_tokens(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(documents)),
        key=lambda index: scores[index],
        reverse=True,
    )

    results = []

    for index in ranked_indices[:candidate_pool]:

        if scores[index] <= 0:
            continue

        results.append(documents[index])

    return results


# ============================================================
# 9. WEIGHTED RECIPROCAL RANK FUSION
# ============================================================

def weighted_rrf(rankings, k=RRF_K):
    """
    Combine dense and BM25 rankings.

    Each ranking is represented as:
        (documents, weight)
    """

    scores = defaultdict(float)
    documents = {}

    for ranking, weight in rankings:

        for rank, document in enumerate(ranking, start=1):

            key = chunk_key(document)

            scores[key] += weight / (k + rank)

            documents[key] = document

    ranked_keys = sorted(
        scores,
        key=scores.get,
        reverse=True,
    )

    return [
        (documents[key], scores[key])
        for key in ranked_keys
    ]


# ============================================================
# 10. BROAD-QUERY CANDIDATE SCORING
# ============================================================

def build_candidate_pool(
    fused_results,
    facet_results,
):
    """
    Build a unique candidate pool from global and facet
    rankings.

    A passage retrieved by any useful search can remain
    available for final selection.
    """

    candidates = {}

    for document, score in fused_results:
        candidates[chunk_key(document)] = document

    for results in facet_results.values():
        for document, score in results:
            candidates[chunk_key(document)] = document

    return list(candidates.values())



def calculate_facet_scores(
    candidates,
    facet_results,
    facet_queries,
):
    """
    Calculate facet relevance using:

    1. Facet-specific evidence terms.
    2. Informative query-token overlap.
    3. Facet retrieval rank.

    Retrieval rank alone cannot establish facet relevance.
    """

    scores = {}

    MIN_FACET_OVERLAP = 0.05
    MIN_EVIDENCE_MATCHES = 1

    for facet_name, facet_query in facet_queries.items():

        query_tokens = set(
            informative_tokens(facet_query)
        )

        evidence_terms = FACET_EVIDENCE_TERMS.get(
            facet_name,
            set(),
        )

        rank_map = {}

        for rank, (document, _) in enumerate(
            facet_results.get(facet_name, []),
            start=1,
        ):
            rank_map[chunk_key(document)] = rank

        for document in candidates:

            key = chunk_key(document)
            rank = rank_map.get(key)

            # Candidate must have appeared in this facet's
            # independent retrieval results.
            if rank is None:
                continue

            document_tokens = set(
                informative_tokens(document.page_content)
            )

            # General query overlap.
            overlap_score = token_overlap(
                query_tokens,
                document_tokens,
            )

            # Facet-specific evidence.
            matched_evidence = (
                evidence_terms & document_tokens
            )

            evidence_count = len(matched_evidence)

            evidence_score = (
                min(
                    evidence_count / 3,
                    1.0,
                )
            )

            # Require actual facet evidence.
            if evidence_count < MIN_EVIDENCE_MATCHES:
                continue

            if overlap_score < MIN_FACET_OVERLAP:
                continue

            # Retrieval rank is a supporting signal.
            rank_score = 1.0 / rank

            facet_score = (
                0.45 * evidence_score
                + 0.35 * overlap_score
                + 0.20 * rank_score
            )

            scores[(key, facet_name)] = facet_score

    return scores



def normalize_global_scores(fused_results):
    """
    Normalize global RRF scores to a 0–1 range.
    """

    if not fused_results:
        return {}

    maximum = max(
        score
        for _, score in fused_results
    )

    if maximum <= 0:
        return {}

    return {
        chunk_key(document): score / maximum
        for document, score in fused_results
    }


# ============================================================
# 11. BALANCED BROAD-QUERY SELECTION
# ============================================================



def select_balanced_results(
    candidates,
    fused_results,
    facet_results,
    facet_queries,
    top_k,
    debug=False,
):
    """
    Balanced selection for broad research-paper questions.

    Five information groups:

    1. Objective + Research Problem
    2. Dataset
    3. Methodology + Algorithms
    4. Experimental Results
    5. Conclusion

    A group is covered only when a selected passage
    satisfies the minimum facet-evidence threshold.
    """

    if not candidates or top_k < 1:
        return []

    global_scores = normalize_global_scores(
        fused_results
    )

    facet_scores = calculate_facet_scores(
        candidates=candidates,
        facet_results=facet_results,
        facet_queries=facet_queries,
    )

    selection_groups = {
        "objective_problem": [
            "objective",
            "problem",
        ],

        "dataset": [
            "dataset",
        ],

        "methodology_algorithms": [
            "methodology",
            "algorithms",
        ],

        "experimental_results": [
            "results",
        ],

        "conclusion": [
            "conclusion",
        ],
    }

    # A passage must meet this score to cover a group.
    MIN_GROUP_SCORE = 0.25

    GLOBAL_WEIGHT = 0.20
    GROUP_WEIGHT = 0.65
    QUALITY_WEIGHT = 0.15

    selected = []
    selected_keys = set()
    covered_groups = set()
    covered_facets = set()

    def get_group_score(document, group_facets):

        key = chunk_key(document)

        scores = [
            facet_scores.get(
                (key, facet_name),
                0.0,
            )
            for facet_name in group_facets
        ]

        return max(scores, default=0.0)

    def get_relevant_facets(document, group_facets):

        key = chunk_key(document)

        return [
            facet_name
            for facet_name in group_facets
            if facet_scores.get(
                (key, facet_name),
                0.0,
            ) >= MIN_GROUP_SCORE
        ]

    def calculate_selection_score(
        document,
        group_score,
    ):

        key = chunk_key(document)

        global_score = global_scores.get(
            key,
            0.0,
        )

        quality_score = content_quality_score(
            document
        )

        base_score = (
            GLOBAL_WEIGHT * global_score
            + GROUP_WEIGHT * group_score
            + QUALITY_WEIGHT * quality_score
        )

        redundancy = max(
            (
                content_similarity(
                    document,
                    selected_document,
                )
                for selected_document, _ in selected
            ),
            default=0.0,
        )

        if redundancy > MAX_CONTENT_SIMILARITY:
            return None

        return base_score * (
            1.0 - 0.60 * redundancy
        )

    # ========================================================
    # PHASE 1: Select one strong passage per information group
    # ========================================================

    for group_name, group_facets in selection_groups.items():

        if len(selected) >= top_k:
            break

        best_document = None
        best_score = float("-inf")
        best_facets = []

        for document in candidates:

            key = chunk_key(document)

            if key in selected_keys:
                continue

            group_score = get_group_score(
                document,
                group_facets,
            )

            # Reject weak or unrelated passages.
            if group_score < MIN_GROUP_SCORE:
                continue

            adjusted_score = calculate_selection_score(
                document,
                group_score,
            )

            if adjusted_score is None:
                continue

            if adjusted_score > best_score:

                best_score = adjusted_score
                best_document = document

                best_facets = get_relevant_facets(
                    document,
                    group_facets,
                )

        if best_document is None:
            continue

        key = chunk_key(best_document)

        selected.append(
            (best_document, best_score)
        )

        selected_keys.add(key)
        covered_groups.add(group_name)
        covered_facets.update(best_facets)

        if debug:

            print(
                f"\nSelected group: {group_name}"
            )

            print(
                f"Chunk: {key}"
            )

            print(
                f"Matched facets: {best_facets}"
            )

            print(
                f"Selection score: {best_score:.4f}"
            )

    # ========================================================
    # PHASE 2: Fill remaining slots
    # ========================================================

    remaining = [
        document
        for document in candidates
        if chunk_key(document) not in selected_keys
    ]

    while remaining and len(selected) < top_k:

        best_document = None
        best_score = float("-inf")

        for document in remaining:

            # Fallback uses global relevance and quality.
            adjusted_score = calculate_selection_score(
                document,
                group_score=0.0,
            )

            if adjusted_score is None:
                continue

            if adjusted_score > best_score:

                best_score = adjusted_score
                best_document = document

        if best_document is None:
            break

        key = chunk_key(best_document)

        selected.append(
            (best_document, best_score)
        )

        selected_keys.add(key)

        remaining = [
            document
            for document in remaining
            if chunk_key(document) != key
        ]

    # ========================================================
    # DEBUG INFORMATION
    # ========================================================

    if debug:

        print(
            "\n========== GROUP COVERAGE =========="
        )

        for group_name, group_facets in selection_groups.items():

            status = (
                "COVERED"
                if group_name in covered_groups
                else "NOT COVERED"
            )

            print(
                f"{group_name}: {status}"
            )

        print(
            "\nCovered facets:",
            sorted(covered_facets),
        )

        print(
            "\nUncovered facets:",
            sorted(
                set(facet_queries) - covered_facets
            ),
        )

        print(
            f"\nSelected passages: {len(selected)} / {top_k}"
        )

    return selected



# ============================================================
# 12. SPECIFIC-QUERY RETRIEVAL
# ============================================================

def retrieve_specific_query(
    question,
    documents,
    vector_store,
    bm25,
    document_id,
    candidate_pool,
    debug,
):
    """Dense + BM25 + RRF for focused questions."""

    dense_results = run_dense_retrieval(
        vector_store=vector_store,
        query=question,
        document_id=document_id,
        candidate_pool=candidate_pool,
    )

    bm25_results = run_bm25_retrieval(
        documents=documents,
        bm25=bm25,
        query=question,
        candidate_pool=candidate_pool,
    )

    if debug:
        debug_results(
            "DENSE RETRIEVAL - ORIGINAL QUESTION",
            dense_results,
        )

        debug_results(
            "BM25 RETRIEVAL - ORIGINAL QUESTION",
            bm25_results,
        )

    fused_results = weighted_rrf([
        (dense_results, 1.0),
        (bm25_results, 1.0),
    ])

    if debug:
        debug_results(
            "SPECIFIC QUERY - HYBRID FUSION",
            fused_results,
            limit=10,
        )

    # Apply administrative penalties.
    adjusted_results = [
        (
            document,
            score * administrative_penalty(document),
        )
        for document, score in fused_results
    ]

    adjusted_results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return adjusted_results[:MAX_QUERY_RESULTS]


# ============================================================
# 13. BROAD-QUERY RETRIEVAL
# ============================================================

def retrieve_broad_query(
    question,
    documents,
    vector_store,
    bm25,
    document_id,
    candidate_pool,
    top_k,
    debug,
):
    """
    Broad-query retrieval.

    The original question and every facet are retrieved
    independently. All candidate passages remain available
    for balanced selection.
    """

    facets = get_summary_facets()

    rankings = []
    facet_results = {}

    # --------------------------------------------------------
    # A. Original question retrieval.
    # --------------------------------------------------------

    original_dense = run_dense_retrieval(
        vector_store=vector_store,
        query=question,
        document_id=document_id,
        candidate_pool=candidate_pool,
    )

    original_bm25 = run_bm25_retrieval(
        documents=documents,
        bm25=bm25,
        query=question,
        candidate_pool=candidate_pool,
    )

    rankings.append(
        (original_dense, ORIGINAL_QUERY_WEIGHT)
    )

    rankings.append(
        (original_bm25, ORIGINAL_QUERY_WEIGHT)
    )

    if debug:
        debug_results(
            "ORIGINAL QUESTION - DENSE",
            original_dense,
        )

        debug_results(
            "ORIGINAL QUESTION - BM25",
            original_bm25,
        )

    # --------------------------------------------------------
    # B. Independent facet retrieval.
    # --------------------------------------------------------

    for facet_name, facet_query in facets.items():

        if debug:
            print(
                f"\n\n========== FACET: {facet_name.upper()} =========="
            )
            print("Search query:", facet_query)

        dense_results = run_dense_retrieval(
            vector_store=vector_store,
            query=facet_query,
            document_id=document_id,
            candidate_pool=candidate_pool,
        )

        bm25_results = run_bm25_retrieval(
            documents=documents,
            bm25=bm25,
            query=facet_query,
            candidate_pool=candidate_pool,
        )

        facet_fused = weighted_rrf([
            (dense_results, 1.0),
            (bm25_results, 1.0),
        ])

        facet_results[facet_name] = facet_fused

        rankings.append(
            (dense_results, FACET_QUERY_WEIGHT)
        )

        rankings.append(
            (bm25_results, FACET_QUERY_WEIGHT)
        )

        if debug:
            debug_results(
                f"{facet_name.upper()} - DENSE",
                dense_results,
            )

            debug_results(
                f"{facet_name.upper()} - BM25",
                bm25_results,
            )

            debug_results(
                f"{facet_name.upper()} - FACET FUSION",
                facet_fused,
                limit=5,
            )

    # --------------------------------------------------------
    # C. Global fusion.
    # --------------------------------------------------------

    fused_results = weighted_rrf(rankings)

    if debug:
        debug_results(
            "BROAD QUERY - GLOBAL WEIGHTED RRF",
            fused_results,
            limit=15,
        )

    # --------------------------------------------------------
    # D. Build a combined candidate pool.
    # --------------------------------------------------------

    candidates = build_candidate_pool(
        fused_results=fused_results,
        facet_results=facet_results,
    )

    candidates = [
        document
        for document in candidates
        if not is_low_information(document)
    ]

    if debug:
        print(
            "\nUnique broad-query candidates:",
            len(candidates),
        )

    # --------------------------------------------------------
    # E. Balanced selection.
    # --------------------------------------------------------

    final_results = select_balanced_results(
        candidates=candidates,
        fused_results=fused_results,
        facet_results=facet_results,
        facet_queries=facets,
        top_k=top_k,
        debug=debug,
    )

    return final_results


# ============================================================
# 14. MAIN RETRIEVAL PIPELINE
# ============================================================

def retrieve_chunks(
    question,
    document_id,
    top_k=5,
    debug=True,
):
    """
    Paper2Clarity hybrid retrieval pipeline.

    Specific questions:
        Dense retrieval
        + BM25
        + Weighted RRF
        + Content-quality adjustment

    Broad questions:
        Original-question retrieval
        + Independent facet retrieval
        + Global weighted RRF
        + Balanced evidence selection

    Reference questions:
        Return reference entries in document order.

    Returns:
        List of (Document, score) tuples.
    """

    # --------------------------------------------------------
    # A. Validate input.
    # --------------------------------------------------------

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not document_id:
        raise ValueError("Document ID is required.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    question = question.strip()

    vector_store = get_vector_store()

    # --------------------------------------------------------
    # B. Load selected document's chunks.
    # --------------------------------------------------------

    paper_data = vector_store.get(
        where={
            "document_id": document_id,
        },
        include=[
            "documents",
            "metadatas",
        ],
    )

    if not paper_data or not paper_data.get("ids"):
        raise ValueError(
            f"No chunks found for document ID: {document_id}. "
            "Please ingest this PDF first."
        )

    documents = []

    for text, metadata in zip(
        paper_data["documents"],
        paper_data["metadatas"],
    ):

        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata=dict(metadata or {}),
            )
        )

    # --------------------------------------------------------
    # C. Reference queries.
    # --------------------------------------------------------

    if is_reference_query(question):

        reference_documents = [
            document
            for document in documents
            if document.metadata.get("content_type") == "reference"
        ]

        reference_documents.sort(
            key=lambda document: (
                document.metadata.get(
                    "element_position",
                    float("inf"),
                ),
                document.metadata.get(
                    "chunk_index",
                    float("inf"),
                ),
            )
        )

        if debug:
            print(
                f"\nFound {len(reference_documents)} reference entries."
            )

        return [
            (document, 1.0)
            for document in reference_documents
        ]

    # --------------------------------------------------------
    # D. Filter research chunks.
    # --------------------------------------------------------

    documents = filter_research_documents(documents)

    if not documents:
        raise ValueError(
            "No eligible research chunks were found "
            "for this document."
        )

    # --------------------------------------------------------
    # E. Candidate pool.
    # --------------------------------------------------------

    candidate_pool = min(
        len(documents),
        max(
            MIN_CANDIDATE_POOL,
            top_k * CANDIDATE_MULTIPLIER,
        ),
        MAX_QUERY_RESULTS,
    )

    if debug:
        print("\n" + "=" * 60)
        print("PAPER2CLARITY RETRIEVAL")
        print("=" * 60)

        print("Document ID:", document_id)
        print("Available research chunks:", len(documents))
        print("Candidate pool:", candidate_pool)
        print("Final passages requested:", top_k)

    # --------------------------------------------------------
    # F. Build BM25 index once per document.
    # --------------------------------------------------------

    tokenized_corpus = [
        tokenize(document.page_content)
        for document in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    # --------------------------------------------------------
    # G. Classify question.
    # --------------------------------------------------------

    broad_query = is_broad_query(question)

    if debug:
        print(
            "\nQuery type:",
            "Broad / multi-facet"
            if broad_query
            else "Specific / relevance-focused",
        )

    # --------------------------------------------------------
    # H. Run retrieval strategy.
    # --------------------------------------------------------

    if broad_query:

        final_results = retrieve_broad_query(
            question=question,
            documents=documents,
            vector_store=vector_store,
            bm25=bm25,
            document_id=document_id,
            candidate_pool=candidate_pool,
            top_k=top_k,
            debug=debug,
        )

    else:

        final_results = retrieve_specific_query(
            question=question,
            documents=documents,
            vector_store=vector_store,
            bm25=bm25,
            document_id=document_id,
            candidate_pool=candidate_pool,
            debug=debug,
        )

        final_results = final_results[:top_k]

    # --------------------------------------------------------
    # I. Final output.
    # --------------------------------------------------------

    if not final_results:

        if debug:
            print("\nNo relevant passages were retrieved.")

        return []

    if debug:
        debug_results(
            "FINAL SELECTED PASSAGES",
            final_results,
            limit=top_k,
        )

        print("\n" + "=" * 60)
        print(
            f"Successfully selected {len(final_results)} passages."
        )
        print("=" * 60)

    return [
        (document, float(score))
        for document, score in final_results
    ]


# ============================================================
# 15. LOCAL TESTING
# ============================================================

def main():

    # Temporary local test ID.
    # The application will pass the selected uploaded
    # document's ID dynamically.
    document_id = "2025"

    question = input(
        "\nAsk a question about the research paper: "
    ).strip()

    if not question:
        print("Please enter a question.")
        return

    try:

        results = retrieve_chunks(
            question=question,
            document_id=document_id,
            top_k=5,
            debug=True,
        )

        print("\n" + "=" * 60)
        print("PAPER2CLARITY - RETRIEVAL RESULTS")
        print("=" * 60)

        for rank, (document, score) in enumerate(
            results,
            start=1,
        ):

            metadata = document.metadata

            print(
                f"\n{'=' * 18} RESULT {rank} {'=' * 18}"
            )

            print(
                "Chunk index:",
                metadata.get("chunk_index"),
            )

            print(
                "Section:",
                metadata.get("section"),
            )

            print(
                "Page:",
                metadata.get("page_number"),
            )

            print(
                f"Retrieval score: {score:.6f}"
            )

            print("\nPassage:\n")
            print(document.page_content)

    except Exception as error:

        print(
            f"\nRetrieval failed: {error}"
        )

        raise


if __name__ == "__main__":
    main()
