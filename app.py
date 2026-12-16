import streamlit as st
from pathlib import Path
import sqlite3
import uuid
import json
import html
import hashlib
import os
import smtplib
from email.message import EmailMessage
from datetime import datetime

from ingest import ingest_pdf
from retrieve import retrieve_chunks
from generator import generate_answer


# ============================================================
# EMAIL CONTACT FORM HELPER
# ============================================================

def send_contact_email(sender_name, sender_email, subject, message):
    """Send the contact form to the site owner's fixed inbox via SMTP.

    Configure EMAIL_SENDER and EMAIL_APP_PASSWORD in Streamlit secrets
    (or environment variables). For Gmail, use an App Password.
    """
    try:
        sender_account = st.secrets.get("EMAIL_SENDER", os.getenv("EMAIL_SENDER", ""))
        app_password = st.secrets.get("EMAIL_APP_PASSWORD", os.getenv("EMAIL_APP_PASSWORD", ""))
    except Exception:
        sender_account = os.getenv("EMAIL_SENDER", "")
        app_password = os.getenv("EMAIL_APP_PASSWORD", "")

    if not sender_account or not app_password:
        return False, (
            "Email sending is not configured yet. Add EMAIL_SENDER and "
            "EMAIL_APP_PASSWORD to Streamlit secrets, then try again."
        )

    email = EmailMessage()
    email["Subject"] = f"Paper2Clarity contact: {subject.strip()}"
    email["From"] = sender_account
    email["To"] = "toranabhay50@gmail.com"
    email["Reply-To"] = sender_email.strip()
    email.set_content(
        f"New message from the Paper2Clarity contact form\n\n"
        f"Name: {sender_name.strip()}\n"
        f"Email: {sender_email.strip()}\n"
        f"Subject: {subject.strip()}\n\n"
        f"Message:\n{message.strip()}\n"
    )

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
            server.login(sender_account, app_password)
            server.send_message(email)
        return True, "Your message has been sent to Abhay."
    except Exception as exc:
        return False, f"Email could not be sent: {exc}"



# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Paper2Clarity | Research Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "paper_library.db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "active_document_id": None,
    "messages_by_document": {},
    "pending_question": None,
    "navigation_target": None,
    "summary_results": {},
    "finding_results": {},
    "insight_results": {},
    "upload_processed_signature": None,
    "main_navigation": "Research Desk",
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Apply navigation requests before instantiating the radio widget.
if st.session_state.navigation_target:
    st.session_state.main_navigation = st.session_state.navigation_target
    st.session_state.navigation_target = None


# ============================================================
# 4. GLOBAL STYLING — IEEE-INSPIRED RESEARCH DESK
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Source+Serif+4:wght@400;500;600;700&display=swap');

:root {
    --paper: #F6F5F0;
    --white: #FFFFFF;
    --ink: #172B45;
    --muted: #65748A;
    --navy: #183451;
    --blue: #315F91;
    --teal: #267C78;
    --border: #DDE2E7;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1500px;
    padding-top: 4.25rem; /* Keep the top brand area below Streamlit's toolbar. */
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    color: var(--ink) !important;
    font-family: 'Source Serif 4', Georgia, serif;
    letter-spacing: -0.35px;
}

p, li, label, .stMarkdown, .stCaption {
    color: #34465C;
}

[data-testid="stSidebar"] {
    background: #EEECE4;
    border-right: 1px solid #D8D5CB;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] * {
    color: #26384E;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px solid #DADDE1;
    border-radius: 12px;
    padding: 10px;
}

/* Brand */
.brand-title {
    color: #183451 !important;
    font-size: 1.3rem;
    font-weight: 800;
    letter-spacing: 1.5px;
}
.brand-subtitle {
    color: #64758A !important;
    font-size: 0.68rem;
    letter-spacing: 2px;
}

/* Editorial headings */
.eyebrow {
    color: #267C78 !important;
    font-size: 0.70rem;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.section-description {
    color: #65748A !important;
    font-size: 0.93rem;
}

/* Keep Streamlit's toolbar in its normal position while giving page content
   enough clearance so the brand and active-paper selector are not covered. */
[data-testid="stHeader"] {
    background: rgba(246,245,240,0.96);
}

/* Uniform process cards in the About page */
.flow-card {
    box-sizing: border-box;
    height: 190px;
    min-height: 190px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
}
.flow-card h4 { margin: 9px 0 7px 0; }
.flow-card p { margin-top: 0; }

/* Hero */
.hero {
    background: linear-gradient(120deg, #142C46, #244E68);
    padding: 2.8rem;
    border-radius: 5px;
    margin-bottom: 25px;
    color: white;
    box-shadow: 0 8px 25px rgba(20,44,70,0.09);
    border-left: 5px solid #65B7AD;
}
.hero h1 {
    color: white !important;
    font-size: 2.5rem;
    line-height: 1.2;
}
.hero p {
    color: #E1EAF0 !important;
    max-width: 760px;
}
.hero-label {
    color: #8DE0D1 !important;
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 15px;
}

/* Content cards */
.card, .document-card, .phase-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 21px;
}
.card {
    min-height: 145px;
}
.card:hover {
    border-color: #8FB9B4;
}
.card h4 {
    color: #183451 !important;
}
.card p {
    color: #65748A !important;
    font-size: 0.88rem;
}
.document-card {
    border-left: 4px solid #267C78;
}
.phase-card {
    min-height: 280px;
}
.phase-label {
    color: #267C78 !important;
    font-weight: 800;
    font-size: 0.72rem;
    letter-spacing: 1.4px;
}

/* Sticky-note navigation */
[data-testid="stSidebar"] [data-testid="stRadio"] {
    padding: 5px 2px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    color: #68768A !important;
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 10px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 9px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"] {
    background: #FFF0A8;
    border: 1px solid #E7D889;
    border-radius: 3px 3px 8px 3px;
    padding: 12px 13px;
    min-height: 45px;
    box-shadow: 2px 3px 5px rgba(40,45,50,0.08);
    transform: rotate(-0.5deg);
    transition: all 0.18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(2) {
    background: #DDEBFA;
    border-color: #B7CDE6;
    transform: rotate(0.5deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(3) {
    background: #DDF0DF;
    border-color: #B9D9BD;
    transform: rotate(-0.4deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(4) {
    background: #F8DFE7;
    border-color: #E8BFCE;
    transform: rotate(0.4deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(5) {
    background: #EAE1F8;
    border-color: #D0C1E9;
    transform: rotate(-0.5deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(6) {
    background: #FCE7D1;
    border-color: #EBD0B1;
    transform: rotate(0.5deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:nth-child(7) {
    background: #E4E8EB;
    border-color: #CBD2D9;
    transform: rotate(-0.3deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"]:hover {
    transform: translateX(4px) rotate(0deg);
    box-shadow: 3px 5px 9px rgba(40,45,50,0.12);
    border-color: #8094A8;
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"][aria-checked="true"] {
    outline: 2px solid #244F72;
    outline-offset: 1px;
    box-shadow: 3px 5px 10px rgba(24,52,81,0.16);
    transform: translateX(5px) rotate(0deg);
}
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radio"] p {
    color: #20344B !important;
    font-size: 0.87rem;
    font-weight: 700;
    opacity: 1 !important;
    margin: 0;
}

/* Explicit button contrast: fixes invisible labels */
.stButton > button, .stDownloadButton > button {
    background: #FFFFFF !important;
    color: #183451 !important;
    border: 1px solid #C9D2DC !important;
    border-radius: 7px !important;
    min-height: 42px;
    font-weight: 700 !important;
    opacity: 1 !important;
    transition: all 0.18s ease;
}
.stButton > button p, .stDownloadButton > button p {
    color: #183451 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: #E9F0F5 !important;
    color: #102B47 !important;
    border-color: #527A9F !important;
}
.stButton > button[kind="primary"],
.stButton > button[kind="primary"] p {
    background: #1E6570 !important;
    color: #FFFFFF !important;
    border-color: #1E6570 !important;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover p {
    background: #164F59 !important;
    color: #FFFFFF !important;
}
.stButton > button:disabled, .stButton > button:disabled p {
    color: #758195 !important;
    background: #E7E9EC !important;
    opacity: 1 !important;
}

/* Inputs and dropdowns */
.stTextInput input, .stTextArea textarea,
.stSelectbox div[data-baseweb="select"], .stNumberInput input {
    color: #183451 !important;
    background: #FFFFFF !important;
}
.stSelectbox [data-testid="stMarkdownContainer"] p,
.stTextInput label, .stSelectbox label {
    color: #34465C !important;
}
[data-baseweb="popover"] * {
    color: #183451;
}

/* Chat */
[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 14px;
    margin-bottom: 10px;
}
[data-testid="stChatInput"] textarea {
    color: #183451 !important;
}

/* Expanders and metrics */
[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 8px;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    padding: 15px;
    border-radius: 8px;
}
[data-testid="stMetricLabel"] {
    color: #65748A !important;
}
[data-testid="stMetricValue"] {
    color: #183451 !important;
}

/* Creator */
.creator-card {
    background: #183451;
    padding: 30px;
    border-radius: 10px;
    color: white;
}
.creator-card h2 {
    color: white !important;
}
.creator-card p {
    color: #D3E4EC !important;
}
.contact-link {
    display: inline-block;
    background: #FFFFFF;
    color: #176B70 !important;
    padding: 10px 16px;
    border-radius: 6px;
    text-decoration: none !important;
    font-weight: 700;
    margin: 5px 8px 5px 0;
}
.app-footer {
    text-align: center;
    color: #7C8794 !important;
    font-size: 0.78rem;
    padding-top: 35px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 5. DATABASE
# ============================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                document_id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                stats TEXT,
                status TEXT DEFAULT 'indexed'
            )
        """)
        conn.commit()


def save_paper(result, original_filename, stored_path):
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO papers
            (document_id, filename, stored_path, uploaded_at, stats, status)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            result["document_id"],
            original_filename,
            str(stored_path),
            datetime.now().isoformat(timespec="seconds"),
            json.dumps(result),
            "indexed",
        ))
        conn.commit()


def get_all_papers():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT document_id, filename, stored_path,
                   uploaded_at, stats, status
            FROM papers
            ORDER BY uploaded_at DESC
        """).fetchall()

    papers = []
    for row in rows:
        papers.append({
            "document_id": row[0],
            "filename": row[1],
            "stored_path": row[2],
            "uploaded_at": row[3],
            "stats": json.loads(row[4]) if row[4] else {},
            "status": row[5],
        })
    return papers


def get_paper(document_id):
    for paper in get_all_papers():
        if paper["document_id"] == document_id:
            return paper
    return None


initialize_database()


# ============================================================
# 6. PAPER AND CONVERSATION HELPERS
# ============================================================

def get_active_paper():
    document_id = st.session_state.active_document_id
    if not document_id:
        return None
    return get_paper(document_id)


def get_active_messages():
    document_id = st.session_state.active_document_id
    if not document_id:
        return []
    return st.session_state.messages_by_document.setdefault(document_id, [])


def switch_paper(document_id):
    st.session_state.active_document_id = document_id
    st.session_state.pending_question = None
    st.rerun()


def navigate_to(page):
    # Use a separate key; never modify the radio's key after it is created.
    st.session_state.navigation_target = page
    st.rerun()


def require_active_paper():
    paper = get_active_paper()
    if not paper:
        st.warning("Upload and index a research paper to access this section.")
        st.stop()
    return paper


# ============================================================
# 7. PDF INGESTION
# ============================================================

def process_uploaded_pdf(uploaded_file):
    original_filename = Path(uploaded_file.name).name
    unique_filename = f"{uuid.uuid4().hex[:10]}_{original_filename}"
    pdf_path = UPLOAD_DIR / unique_filename

    with open(pdf_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    result = ingest_pdf(pdf_path)
    save_paper(result, original_filename, pdf_path)
    return result


# ============================================================
# 8. RAG FUNCTIONS
# ============================================================

def ask_research_question(question):
    paper = get_active_paper()
    if not paper:
        raise ValueError("No active research paper selected.")

    retrieved_chunks = retrieve_chunks(
        question=question,
        document_id=paper["document_id"],
        top_k=5,
    )
    answer = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )
    return answer, retrieved_chunks


def generate_research_section(question):
    with st.spinner("Retrieving relevant research evidence..."):
        return ask_research_question(question)


# ============================================================
# 9. COMMON DISPLAY FUNCTIONS
# ============================================================

def section_heading(eyebrow, heading, description=None):
    st.markdown(
        f'<div class="eyebrow">{html.escape(eyebrow)}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(f"## {heading}")
    if description:
        st.markdown(
            f'<p class="section-description">{html.escape(description)}</p>',
            unsafe_allow_html=True,
        )


def display_feature(icon, heading, description):
    st.markdown(f"""
    <div class="card">
        <div style="font-size:1.7rem; margin-bottom:10px;">{icon}</div>
        <h4>{html.escape(heading)}</h4>
        <p>{html.escape(description)}</p>
    </div>
    """, unsafe_allow_html=True)


def display_footer():
    st.markdown("""
    <div class="app-footer">
        <strong>Paper2Clarity</strong> · Research made understandable.
        <br>Created by Abhay Toran
    </div>
    """, unsafe_allow_html=True)


def display_sources(retrieved_chunks):
    if not retrieved_chunks:
        st.info("No source passages were retrieved.")
        return

    with st.expander(
        f"Explore {len(retrieved_chunks)} supporting passages",
        expanded=False,
    ):
        for index, (document, score) in enumerate(retrieved_chunks, start=1):
            metadata = document.metadata or {}
            page = metadata.get("page_number", "N/A")
            section = metadata.get("section", "Unknown section")
            chunk_id = metadata.get("chunk_id", "N/A")

            with st.container(border=True):
                st.markdown(f"**Source {index} · Page {page}**")
                try:
                    score_text = f"{float(score):.4f}"
                except (ValueError, TypeError):
                    score_text = str(score)

                st.caption(
                    f"Section: {section} | Chunk: {chunk_id} | Score: {score_text}"
                )
                st.write(document.page_content)


# ============================================================
# 10. TOP BAR
# ============================================================

papers = get_all_papers()
active_paper = get_active_paper()

top_col1, top_col2 = st.columns([3, 2])

with top_col1:
    st.markdown("""
    <div style="padding:8px 0 12px 0;">
        <div class="eyebrow">IEEE-INSPIRED RESEARCH WORKSPACE</div>
        <h3 style="margin:0; font-family:'Source Serif 4',Georgia,serif;">
            Paper2Clarity
        </h3>
        <div style="font-size:0.78rem; color:#65748A; margin-top:4px;">
            Read · Understand · Explore · Discover
        </div>
    </div>
    """, unsafe_allow_html=True)

with top_col2:
    if papers:
        paper_options = {
            paper["document_id"]: paper["filename"] for paper in papers
        }
        paper_ids = list(paper_options.keys())
        active_id = st.session_state.active_document_id
        current_index = paper_ids.index(active_id) if active_id in paper_ids else 0

        selected_document = st.selectbox(
            "Active research paper",
            options=paper_ids,
            format_func=lambda x: paper_options[x],
            index=current_index,
            key="topbar_paper_selector",
        )

        if selected_document != st.session_state.active_document_id:
            st.session_state.active_document_id = selected_document
            st.session_state.pending_question = None
            st.rerun()
    else:
        st.caption("No paper selected")

st.divider()


# ============================================================
# 11. SIDEBAR AND NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="padding:12px 4px 20px 4px;">
        <div style="font-size:2rem;">📘</div>
        <div class="brand-title">PAPER2CLARITY</div>
        <div class="brand-subtitle">RESEARCH. UNDERSTOOD.</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()
    st.markdown("#### YOUR RESEARCH DESK")

    pages = [
        "Research Desk",
        "Ask the Paper",
        "Paper Summary",
        "Findings & Contributions",
        "Research Insights",
        "My Library",
        "About Paper2Clarity",
    ]

    selected_page = st.radio(
        "Navigation",
        pages,
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.divider()
    st.markdown("#### ADD A RESEARCH PAPER")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        key="main_pdf_uploader",
        help="Upload another research paper without removing previous papers.",
    )

    if uploaded_file:
        st.caption(uploaded_file.name)
        file_bytes = uploaded_file.getvalue()
        file_signature = hashlib.sha256(file_bytes).hexdigest()

        already_processed = (
            st.session_state.upload_processed_signature == file_signature
        )

        if already_processed:
            st.success("This upload has already been processed.")

        elif st.button(
            "Process and Add Paper",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.status("Processing research paper...", expanded=True) as status:
                    st.write("Saving uploaded PDF...")
                    st.write("Extracting document structure...")
                    st.write("Creating searchable knowledge base...")

                    result = process_uploaded_pdf(uploaded_file)

                    status.update(
                        label="Research paper indexed successfully!",
                        state="complete",
                        expanded=False,
                    )

                st.session_state.upload_processed_signature = file_signature
                st.session_state.active_document_id = result["document_id"]
                st.session_state.pending_question = None
                st.success("Paper added to your library.")
                st.rerun()

            except Exception as error:
                st.error(f"Processing failed: {error}")

    st.divider()
    st.markdown("#### CURRENT PAPER")

    active_paper = get_active_paper()
    if active_paper:
        st.success("Indexed and ready")
        st.caption(active_paper["filename"])
        stats = active_paper["stats"]
        st.caption(f"Research chunks: {stats.get('research_chunks', 'N/A')}")
        st.caption(f"Reference chunks: {stats.get('reference_chunks', 'N/A')}")
    else:
        st.info("No active paper.")

    st.divider()

    if st.button("Clear Current Conversation", use_container_width=True):
        if st.session_state.active_document_id:
            st.session_state.messages_by_document[
                st.session_state.active_document_id
            ] = []
        st.rerun()

    st.markdown("""
    <div style="padding-top:25px; color:#64758A; font-size:0.75rem;">
        Built for students, researchers and curious minds.
        <br><br><strong>Paper2Clarity · Phase 1</strong>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# 12. PAGE: RESEARCH DESK
# ============================================================

if selected_page == "Research Desk":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">YOUR AI RESEARCH COMPANION</div>
        <h1>Understand research.<br>Beyond the abstract.</h1>
        <p>
            Turn complex research papers into understandable knowledge.
            Explore methodologies, examine findings and ask questions
            with answers grounded in your research documents.
        </p>
    </div>
    """, unsafe_allow_html=True)

    active_paper = get_active_paper()

    if active_paper:
        section_heading(
            "ACTIVE RESEARCH DOCUMENT",
            "Your research workspace",
            "Everything starts with the paper you are currently exploring.",
        )

        safe_filename = html.escape(active_paper["filename"])
        st.markdown(f"""
        <div class="document-card">
            <div class="eyebrow">CURRENTLY EXPLORING</div>
            <h3>📄 {safe_filename}</h3>
            <strong style="color:#287A5B;">INDEXED · READY</strong>
        </div>
        """, unsafe_allow_html=True)

        stats = active_paper["stats"]
        col1, col2, col3 = st.columns(3)
        col1.metric("Research chunks", stats.get("research_chunks", "—"))
        col2.metric("Reference chunks", stats.get("reference_chunks", "—"))
        col3.metric("Extracted elements", stats.get("extracted_elements", "—"))

        st.write("")
        section_heading(
            "EXPLORE YOUR PAPER",
            "Research tools",
            "Choose an area to start understanding your paper.",
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            display_feature("💬", "Ask the Paper", "Ask questions and get evidence-based answers.")
            if st.button("Open Research Chat", key="open_chat"):
                navigate_to("Ask the Paper")

        with c2:
            display_feature("📄", "Paper Summary", "Explore the objective, methodology and conclusion.")
            if st.button("View Summary", key="open_summary"):
                navigate_to("Paper Summary")

        with c3:
            display_feature("📊", "Research Insights", "Explore algorithms, datasets and evaluation metrics.")
            if st.button("Explore Insights", key="open_insights"):
                navigate_to("Research Insights")

        st.write("")
        section_heading("START A CONVERSATION", "Suggested research questions")

        suggestions = [
            "What is the main objective of this paper?",
            "Explain the proposed methodology.",
            "What are the major contributions?",
            "What are the limitations?",
        ]

        for i in range(0, len(suggestions), 2):
            cols = st.columns(2)
            for j in range(2):
                index = i + j
                if index < len(suggestions):
                    with cols[j]:
                        if st.button(
                            suggestions[index],
                            key=f"overview_suggestion_{index}",
                            use_container_width=True,
                        ):
                            st.session_state.pending_question = suggestions[index]
                            navigate_to("Ask the Paper")

    else:
        st.markdown("""
        <div class="card" style="padding:35px;">
            <div class="eyebrow">WELCOME TO PAPER2CLARITY</div>
            <h2>Start exploring academic research.</h2>
            <p>
                Upload a research paper using the left sidebar.
                Your PDF will be processed into a searchable knowledge
                base, allowing you to ask questions and explore
                the research through an AI-powered interface.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        c1, c2, c3 = st.columns(3)
        with c1:
            display_feature("📄", "Paper understanding", "Understand research problems, objectives and contributions.")
        with c2:
            display_feature("⚙️", "Methodology exploration", "Explore algorithms, models and research workflows.")
        with c3:
            display_feature("📊", "Results and findings", "Understand experiments, metrics and conclusions.")

        st.write("")
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("#### How it works")
                st.markdown("""
                1. Upload an academic PDF.
                2. Extract and process its contents.
                3. Retrieve relevant passages.
                4. Ask questions about the research.
                5. Explore answers with source references.
                """)
        with right:
            with st.container(border=True):
                st.markdown("#### Designed for")
                st.markdown("""
                - Students learning academic research.
                - Researchers exploring technical papers.
                - Developers studying new methodologies.
                - Anyone who wants to understand complex papers.
                """)


# ============================================================
# 13. PAGE: ASK THE PAPER
# ============================================================

elif selected_page == "Ask the Paper":
    paper = require_active_paper()
    section_heading(
        "RESEARCH CONVERSATION",
        "Chat with your research paper",
        f"Ask questions grounded in {paper['filename']}.",
    )
    st.caption("Answers are generated using retrieved passages from your active paper.")

    messages = get_active_messages()

    if not messages:
        st.info("Start with a suggested question or ask anything about your paper.")
        suggestions = [
            "Summarize this research paper.",
            "What problem does this paper address?",
            "Explain the methodology step by step.",
            "Which algorithms are used?",
            "Explain the key findings.",
            "What are the limitations?",
        ]
        cols = st.columns(2)
        for index, suggestion in enumerate(suggestions):
            with cols[index % 2]:
                if st.button(
                    suggestion,
                    key=f"chat_suggestion_{index}",
                    use_container_width=True,
                ):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                display_sources(message["sources"])

    user_question = st.chat_input("Ask anything about this research paper...")

    if st.session_state.pending_question:
        user_question = st.session_state.pending_question
        st.session_state.pending_question = None

    if user_question:
        messages.append({"role": "user", "content": user_question})

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching research evidence..."):
                    answer, sources = ask_research_question(user_question)

                st.markdown(answer)
                display_sources(sources)
                messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as error:
                error_message = f"Unable to generate answer: {error}"
                st.error(error_message)
                messages.append({
                    "role": "assistant",
                    "content": error_message,
                })


# ============================================================
# 14. PAGE: PAPER SUMMARY
# ============================================================

elif selected_page == "Paper Summary":
    paper = require_active_paper()
    section_heading(
        "UNDERSTAND THE PAPER",
        "Research paper summary",
        "Explore the central ideas and structure of your selected paper.",
    )

    summary_sections = {
        "Research problem": (
            "Explain the research problem addressed by this paper, "
            "the motivation behind it and why it is important."
        ),
        "Research objective": (
            "What are the main objectives and research questions of this paper?"
        ),
        "Methodology": (
            "Explain the proposed methodology step by step, including "
            "the models, algorithms and workflow used."
        ),
        "Experimental setup": (
            "Describe the datasets, experimental setup, evaluation "
            "methods and comparison approaches used in this paper."
        ),
        "Conclusion": (
            "Explain the main conclusions and outcomes reported by the authors."
        ),
    }

    selected_summary = st.selectbox(
        "Select a summary section",
        list(summary_sections.keys()),
        key="summary_section_selector",
    )

    if st.button("Generate Section", type="primary"):
        try:
            answer, sources = generate_research_section(summary_sections[selected_summary])
            key = (paper["document_id"], selected_summary)
            st.session_state.summary_results[key] = {
                "answer": answer,
                "sources": sources,
            }
        except Exception as error:
            st.error(f"Could not generate section: {error}")

    result_key = (paper["document_id"], selected_summary)
    if result_key in st.session_state.summary_results:
        result = st.session_state.summary_results[result_key]
        st.markdown("### " + selected_summary)
        st.markdown(result["answer"])
        display_sources(result["sources"])


# ============================================================
# 15. PAGE: FINDINGS AND CONTRIBUTIONS
# ============================================================

elif selected_page == "Findings & Contributions":
    paper = require_active_paper()
    section_heading(
        "RESEARCH ANALYSIS",
        "Findings and contributions",
        "Explore what the paper contributes and what its results demonstrate.",
    )

    finding_sections = {
        "Key findings": (
            "Identify and explain the key findings and results reported "
            "in this research paper."
        ),
        "Research contributions": (
            "What are the main technical and scientific contributions "
            "claimed by the authors?"
        ),
        "Performance evaluation": (
            "Explain the reported performance evaluation, metrics, "
            "experimental results and comparisons."
        ),
        "Research limitations": (
            "Identify limitations explicitly discussed by the authors. "
            "Distinguish author-stated limitations from limitations "
            "that can be inferred from the paper."
        ),
        "Future work": (
            "What future research directions or improvements are mentioned "
            "in this paper?"
        ),
    }

    selected_finding = st.selectbox(
        "Choose an analysis",
        list(finding_sections.keys()),
        key="finding_selector",
    )

    if st.button("Analyze Research", type="primary"):
        try:
            answer, sources = generate_research_section(finding_sections[selected_finding])
            key = (paper["document_id"], selected_finding)
            st.session_state.finding_results[key] = {
                "answer": answer,
                "sources": sources,
            }
        except Exception as error:
            st.error(f"Analysis failed: {error}")

    result_key = (paper["document_id"], selected_finding)
    if result_key in st.session_state.finding_results:
        result = st.session_state.finding_results[result_key]
        st.markdown("### " + selected_finding)
        st.markdown(result["answer"])
        display_sources(result["sources"])


# ============================================================
# 16. PAGE: RESEARCH INSIGHTS
# ============================================================

elif selected_page == "Research Insights":
    paper = require_active_paper()
    section_heading(
        "DEEPER RESEARCH EXPLORATION",
        "Research insights",
        "Investigate the technical components of the research paper.",
    )

    insight_sections = {
        "Algorithms and models": (
            "Identify all algorithms, models and architectures used in the paper. "
            "Explain their individual roles and how they work together."
        ),
        "Datasets and data sources": (
            "Identify the datasets and data sources used in this research. "
            "Explain their purpose and characteristics."
        ),
        "Evaluation metrics": (
            "Identify all evaluation metrics used in the paper and explain "
            "what each metric measures."
        ),
        "Equations and mathematical concepts": (
            "Explain the important equations and mathematical concepts used "
            "in this paper, including their variables."
        ),
        "Research workflow": (
            "Describe the complete research workflow from input data through "
            "processing, model execution and output."
        ),
        "Comparison with existing approaches": (
            "Explain how the proposed approach compares with previous or "
            "baseline methods according to the paper."
        ),
    }

    selected_insight = st.selectbox(
        "Select an insight",
        list(insight_sections.keys()),
        key="insight_selector",
    )

    if st.button("Explore Insight", type="primary"):
        try:
            answer, sources = generate_research_section(insight_sections[selected_insight])
            key = (paper["document_id"], selected_insight)
            st.session_state.insight_results[key] = {
                "answer": answer,
                "sources": sources,
            }
        except Exception as error:
            st.error(f"Could not generate insight: {error}")

    result_key = (paper["document_id"], selected_insight)
    if result_key in st.session_state.insight_results:
        result = st.session_state.insight_results[result_key]
        st.markdown("### " + selected_insight)
        st.markdown(result["answer"])
        display_sources(result["sources"])


# ============================================================
# 17. PAGE: MY LIBRARY
# ============================================================

elif selected_page == "My Library":
    section_heading(
        "YOUR RESEARCH COLLECTION",
        "Paper library",
        "Manage and switch between your previously indexed research papers.",
    )

    papers = get_all_papers()

    if not papers:
        st.info("Your library is empty. Upload a research paper using the sidebar to get started.")
    else:
        st.markdown(f"**{len(papers)} indexed paper(s)**")
        search_text = st.text_input(
            "Search your library",
            placeholder="Search by PDF filename...",
        )

        filtered_papers = [
            paper for paper in papers
            if search_text.lower() in paper["filename"].lower()
        ]

        for paper in filtered_papers:
            is_active = paper["document_id"] == st.session_state.active_document_id

            with st.container(border=True):
                left, right = st.columns([4, 1])

                with left:
                    st.markdown(f"### 📄 {html.escape(paper['filename'])}")
                    st.caption(f"Added: {paper['uploaded_at']}")
                    st.caption(f"Status: {paper['status']}")
                    if is_active:
                        st.success("Currently active")

                with right:
                    if is_active:
                        st.button(
                            "Active",
                            key=f"active_{paper['document_id']}",
                            disabled=True,
                        )
                    elif st.button(
                        "Open Paper",
                        key=f"open_{paper['document_id']}",
                        type="primary",
                    ):
                        switch_paper(paper["document_id"])

                stats = paper["stats"]
                col1, col2, col3 = st.columns(3)
                col1.metric("Research chunks", stats.get("research_chunks", "—"))
                col2.metric("Reference chunks", stats.get("reference_chunks", "—"))
                col3.metric("Extracted elements", stats.get("extracted_elements", "—"))

    st.divider()
    st.caption(
        "Your indexed papers are stored in the local library database. "
        "The original PDF files and ChromaDB records are retained."
    )


# ============================================================
# 18. PAGE: ABOUT PAPER2CLARITY
# ============================================================

elif selected_page == "About Paper2Clarity":
    st.markdown("""
    <div class="hero">
        <div class="hero-label">THE STORY BEHIND THE PROJECT</div>
        <h1>About Paper2Clarity</h1>
        <p>
            Making academic research easier to understand, explore
            and learn from through Retrieval-Augmented Generation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    section_heading("THE IDEA", "Research papers should be easier to understand.")

    st.markdown("""
    Research papers contain valuable knowledge, innovative ideas,
    complex methodologies and important findings. However,
    understanding them can be challenging, particularly when
    they contain unfamiliar terminology, mathematical explanations,
    algorithms and technical results.

    **Paper2Clarity** is designed to bridge this gap.

    It is an AI-powered research paper assistant that allows users
    to upload academic PDFs, ask questions about their content and
    receive explanations grounded in the uploaded documents.

    The objective is not just to summarize research, but to help
    users explore and understand the actual research.
    """)

    st.divider()
    section_heading("HOW IT WORKS", "From research paper to understandable insights")

    flow_items = [
        ("📄", "Upload", "Import a research PDF."),
        ("🔍", "Extract", "Extract document structure and content."),
        ("✂️", "Chunk", "Divide content into searchable passages."),
        ("🧠", "Retrieve", "Find relevant evidence."),
        ("💬", "Explain", "Generate grounded answers."),
    ]

    columns = st.columns(5)
    for column, (icon, title, description) in zip(columns, flow_items):
        with column:
            st.markdown(f"""
            <div class="card flow-card">
                <div style="font-size:1.7rem;">{icon}</div>
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    section_heading("TECHNOLOGY STACK", "Technology behind Paper2Clarity")

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("#### Document processing")
            st.markdown("""
            - Python — Core application language.
            - Docling — PDF extraction and document structure.
            - LangChain — Text splitting and RAG integration.
            - Recursive Character Text Splitter — Chunking.
            """)
    with right:
        with st.container(border=True):
            st.markdown("#### Retrieval and generation")
            st.markdown("""
            - Hugging Face — BAAI/bge-small-en-v1.5 embeddings.
            - ChromaDB — Vector storage.
            - Hybrid Retrieval — Dense retrieval and BM25.
            - OpenRouter — LLM access.
            - Streamlit — Interactive application interface.
            """)

    st.divider()
    section_heading("PROJECT ROADMAP", "The vision: Phase 1 and Phase 2")

    phase1, phase2 = st.columns(2)
    with phase1:
        st.markdown("""
        <div class="phase-card">
            <div class="phase-label">PHASE 1 · CURRENT VERSION</div>
            <h3>Research Paper Assistant</h3>
            <p>Establish a reliable foundation for understanding an individual research paper.</p>
            <ul>
                <li>PDF upload and document processing</li>
                <li>Structured extraction and chunking</li>
                <li>Embedding generation and vector storage</li>
                <li>Hybrid information retrieval</li>
                <li>RAG-based question answering</li>
                <li>Source references and research chat</li>
                <li>Multiple paper library</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with phase2:
        st.markdown("""
        <div class="phase-card">
            <div class="phase-label">PHASE 2 · FUTURE VISION</div>
            <h3>Intelligent Research Explorer</h3>
            <p>Evolve from answering questions into helping users deeply explore and connect research.</p>
            <ul>
                <li>Advanced section-wise paper exploration</li>
                <li>Detailed methodology explanations</li>
                <li>Research contribution and limitation analysis</li>
                <li>Multi-paper comparison and synthesis</li>
                <li>Research gap identification</li>
                <li>Visual workflows and concept maps</li>
                <li>Advanced research insights</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    section_heading("CREATOR", "Built by Abhay Toran")

    st.markdown("""
    <div class="creator-card">
        <div style="font-size:0.72rem; letter-spacing:2px;
                    color:#8DE0D1; font-weight:800;">
            PROJECT DEVELOPER
        </div>
        <h2>Abhay Toran</h2>
        <p>
            Building practical AI-powered solutions that make
            complex information easier to understand and use.
        </p>
        <p>
            I welcome feedback, suggestions, collaboration ideas
            and conversations with students, researchers and developers.
        </p>
        <a class="contact-link"
           href="https://www.linkedin.com/in/abhaytoran"
           target="_blank" rel="noopener noreferrer">Connect on LinkedIn</a>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Send a message")
    st.caption("Your message will be delivered directly to Abhay's inbox.")
    with st.form("contact_abhay_form", clear_on_submit=True):
        st.text_input("To", value="toranabhay50@gmail.com", disabled=True)
        contact_name = st.text_input("Your name", placeholder="Enter your name")
        contact_email = st.text_input("Your email", placeholder="you@example.com")
        contact_subject = st.text_input("Subject", placeholder="What would you like to discuss?")
        contact_message = st.text_area("Message", placeholder="Write your message here...", height=150)
        send_clicked = st.form_submit_button("Send message", type="primary", use_container_width=True)

    if send_clicked:
        if not all([contact_name.strip(), contact_email.strip(), contact_subject.strip(), contact_message.strip()]):
            st.warning("Please complete all fields before sending.")
        elif "@" not in contact_email or "." not in contact_email.rsplit("@", 1)[-1]:
            st.warning("Please enter a valid email address.")
        else:
            with st.spinner("Sending your message..."):
                sent, status_message = send_contact_email(
                    contact_name, contact_email, contact_subject, contact_message
                )
            if sent:
                st.success(status_message)
            else:
                st.error(status_message)



# ============================================================
# 19. FOOTER
# ============================================================

display_footer()
