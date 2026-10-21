```python
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pypdf import PdfReader
from docx import Document
import re
import html

# ==================================================
# PAGE CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📘",
    layout="wide"
)

# ==================================================
# CUSTOM CSS
# ==================================================
st.markdown("""
<style>
/* Main background and default text */
.stApp {
    background: #0f172a;
    color: #f8fafc;
}

[data-testid="stAppViewContainer"] {
    background: #0f172a;
}

[data-testid="stHeader"] {
    background: #0f172a;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827;
}

[data-testid="stSidebar"] * {
    color: #f8fafc;
}

/* General text */
.stMarkdown,
.stMarkdown p,
.stMarkdown li {
    color: #f8fafc;
}

h1, h2, h3, h4 {
    color: #f8fafc;
}

/* Main title */
.main-title {
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 800;
    text-align: center;
    color: #38bdf8;
    margin: 5px 0 10px 0;
    letter-spacing: -1px;
}

.subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 19px;
    margin-bottom: 35px;
}

/* Section headings */
.section-title {
    color: #38bdf8;
    font-size: 24px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Upload area */
[data-testid="stFileUploader"] {
    background: #1e293b;
    border: 1px solid #38bdf8;
    border-radius: 18px;
    padding: 18px;
}

[data-testid="stFileUploader"] section {
    background: #172554;
    border: 1px dashed #38bdf8;
    border-radius: 12px;
}

[data-testid="stFileUploader"] section * {
    color: #f8fafc !important;
}

[data-testid="stFileUploader"] button {
    background: #0284c7;
    color: white !important;
    border: none;
    border-radius: 8px;
}

[data-testid="stFileUploader"] small {
    color: #cbd5e1 !important;
}

/* Question input */
.stTextInput label {
    color: #e2e8f0 !important;
    font-weight: 600;
}

.stTextInput input {
    background: #1e293b !important;
    color: #ffffff !important;
    border: 2px solid #38bdf8 !important;
    border-radius: 12px !important;
    padding: 13px !important;
}

.stTextInput input::placeholder {
    color: #94a3b8 !important;
}

/* Buttons */
.stButton button {
    background: linear-gradient(90deg, #0284c7, #0ea5e9);
    color: #ffffff !important;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
}

.stButton button:hover {
    background: linear-gradient(90deg, #0369a1, #0284c7);
    border: 1px solid #7dd3fc;
}

/* Answer card */
.answer-box {
    background: linear-gradient(135deg, #115e59, #134e4a);
    border: 1px solid #2dd4bf;
    border-radius: 16px;
    padding: 24px;
    color: #ffffff !important;
    font-size: 18px;
    line-height: 1.8;
    margin-top: 10px;
    overflow-wrap: anywhere;
    box-shadow: 0 5px 20px rgba(20, 184, 166, 0.12);
}

/* Information cards */
.info-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px;
    margin: 8px 0;
}

.muted-text {
    color: #cbd5e1;
    font-size: 14px;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #172033;
    border: 1px solid #334155;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #f8fafc !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #94a3b8;
    padding: 20px 0;
    font-size: 14px;
}

/* Responsive layout */
@media (max-width: 640px) {
    .main-title {
        font-size: 36px;
    }

    .subtitle {
        font-size: 15px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================
st.markdown(
    '<div class="main-title">📘 DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart AI-Powered Document Question Answering System'
    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# SIDEBAR
# ==================================================
with st.sidebar:
    st.markdown("## ⚡ DocuMind AI")
    st.markdown("---")

    st.markdown("### ✨ Features")
    st.markdown("""
    - 📄 PDF document support
    - 📝 Word document support
    - 📃 Text file support
    - 🧠 AI semantic search
    - 🔎 Context retrieval
    - 💬 Natural-language questions
    """)

    st.markdown("---")

    st.markdown("### 🚀 How to use")
    st.markdown("""
    1. Upload a document.
    2. Wait for processing.
    3. Enter your question.
    4. View the most relevant answer.
    """)

    st.markdown("---")
    st.caption("Powered by NLP and Sentence Transformers")


# ==================================================
# LOAD AI MODEL
# ==================================================
@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ==================================================
# DOCUMENT TEXT EXTRACTION
# ==================================================
def read_txt(file):
    raw = file.getvalue()

    # Try common text encodings
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue

    return raw.decode("utf-8", errors="replace")


def read_pdf(file):
    pdf = PdfReader(file)
    pages = []

    for page in pdf.pages:
        extracted = page.extract_text()

        if extracted:
            pages.append(extracted)

    return "\n".join(pages)


def read_docx(file):
    doc = Document(file)
    parts = []

    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    # Include text inside Word tables
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(
                cell.text.strip() for cell in row.cells
                if cell.text.strip()
            )
            if row_text:
                parts.append(row_text)

    return "\n".join(parts)


# ==================================================
# SPLIT DOCUMENT INTO CHUNKS
# ==================================================
def split_into_chunks(text, max_words=100):
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return []

    # Split on sentence endings while retaining useful text
    sentences = re.split(r"(?<=[.!?])\s+", text)

    chunks = []
    current_words = []

    for sentence in sentences:
        words = sentence.split()

        if not words:
            continue

        while words:
            space_left = max_words - len(current_words)

            if space_left <= 0:
                chunks.append(" ".join(current_words))
                current_words = []
                space_left = max_words

            current_words.extend(words[:space_left])
            words = words[space_left:]

            if len(current_words) >= max_words:
                chunks.append(" ".join(current_words))
                current_words = []

    if current_words:
        chunks.append(" ".join(current_words))

    # Remove extremely short chunks
    return [chunk for chunk in chunks if len(chunk.strip()) > 10]


# ==================================================
# DOCUMENT UPLOAD
# ==================================================
st.markdown(
    '<div class="section-title">📂 Upload Your Document</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a PDF, Word document, or text file",
    type=["pdf", "docx", "txt"],
    help="Supported formats: PDF, DOCX, TXT"
)

if uploaded_file is not None:
    file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)

    st.caption(
        f"Selected: {uploaded_file.name} "
        f"• {file_size_mb:.2f} MB"
    )


# ==================================================
# PROCESS DOCUMENT
# ==================================================
if uploaded_file is not None:

    file_signature = (
        uploaded_file.name,
        len(uploaded_file.getvalue()),
        hash(uploaded_file.getvalue())
    )

    # Process only when a new document is uploaded
    if st.session_state.get("file_signature") != file_signature:

        st.session_state.pop("document", None)
        st.session_state.pop("chunks", None)
        st.session_state.pop("embeddings", None)
        st.session_state.pop("last_answer", None)

        try:
            with st.spinner("📖 Reading your document..."):

                extension = uploaded_file.name.rsplit(".", 1)[-1].lower()

                if extension == "txt":
                    document = read_txt(uploaded_file)

                elif extension == "pdf":
                    document = read_pdf(uploaded_file)

                elif extension == "docx":
                    document = read_docx(uploaded_file)

                else:
                    st.error("Unsupported file format.")
                    st.stop()

            if not document.strip():
                st.error(
                    "No readable text was found. "
                    "If this is a scanned PDF, OCR may be required."
                )
                st.stop()

            chunks = split_into_chunks(document)

            if not chunks:
                st.error("The document does not contain enough readable text.")
                st.stop()

            with st.spinner(
                "🧠 AI is creating document embeddings. Please wait..."
            ):
                model = load_model()
                embeddings = model.encode(
                    chunks,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )

            st.session_state["document"] = document
            st.session_state["chunks"] = chunks
            st.session_state["embeddings"] = embeddings
            st.session_state["file_signature"] = file_signature

            st.success(
                f"✅ Document processed successfully! "
                f"{len(chunks)} text chunks created."
            )

        except Exception as error:
            st.error(
                "The document could not be processed. "
                "Please check the file and try again."
            )
            st.exception(error)


# ==================================================
# QUESTION AND ANSWER SECTION
# ==================================================
if (
    uploaded_file is not None
    and "chunks" in st.session_state
    and "embeddings" in st.session_state
):

    st.markdown("---")

    st.markdown(
        '<div class="section-title">'
        '💬 Ask Anything About Your Document'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form("question_form"):
        query = st.text_input(
            "Your question",
            placeholder="Example: What is the main topic of this document?"
        )

        submitted = st.form_submit_button(
            "🔍 Find Answer",
            use_container_width=True
        )

    if submitted:
        if not query.strip():
            st.warning("Please enter a question first.")

        else:
            try:
                with st.spinner("🔎 Searching for the best matching answer..."):

                    model = load_model()

                    query_embedding = model.encode(
                        [query.strip()],
                        convert_to_numpy=True
                    )

                    chunks = st.session_state["chunks"]
                    embeddings = st.session_state["embeddings"]

                    similarities = cosine_similarity(
                        query_embedding,
                        embeddings
                    )[0]

                    # Find the most similar text chunk
                    top_indices = similarities.argsort()[::-1]
                    best_index = int(top_indices[0])

                    answer = chunks[best_index]
                    score = float(similarities[best_index])

                    st.session_state["last_answer"] = {
                        "question": query.strip(),
                        "answer": answer,
                        "score": score,
                        "matches": [
                            {
                                "text": chunks[int(i)],
                                "score": float(similarities[int(i)])
                            }
                            for i in top_indices[:3]
                        ]
                    }

            except Exception as error:
                st.error("Unable to search the document.")
                st.exception(error)


# ==================================================
# DISPLAY ANSWER
# ==================================================
if "last_answer" in st.session_state:

    result = st.session_state["last_answer"]

    st.markdown("### 🎯 AI Answer")

    # Escape document text to prevent HTML injection
    safe_answer = html.escape(result["answer"])

    st.markdown(
        f'<div class="answer-box">{safe_answer}</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Similarity score: "
        f"{result['score']:.2f} "
        "(higher scores indicate greater semantic similarity)"
    )

    with st.expander("🔍 View Retrieved Context"):
        st.write(result["answer"])

    with st.expander("📚 View Other Relevant Matches"):
        for index, match in enumerate(result["matches"], start=1):
            st.markdown(f"**Match {index}**")
            st.write(match["text"])
            st.caption(
                f"Similarity score: {match['score']:.2f}"
            )
            if index < len(result["matches"]):
                st.markdown("---")


# ==================================================
# FOOTER
# ==================================================
st.markdown("---")

st.markdown(
    """
    <div class="footer">
        🚀 Powered by NLP, Sentence Transformers & Semantic Search
        <br>
        DocuMind AI • Intelligent Document Retrieval
    </div>
    """,
    unsafe_allow_html=True
)
```
