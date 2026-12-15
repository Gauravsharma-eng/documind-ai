import os
import uuid
import tempfile

import streamlit as st
from PIL import Image
from groq import Groq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------- ⚙️ CONSTANTS ----------------
MODEL_NAME = "openai/gpt-oss-20b"   # change here if the model is ever retired
EMBED_MODEL = "all-MiniLM-L6-v2"
MAX_FILE_MB = 20
MAX_PAGES = 100
TOP_K = 4
HISTORY_LIMIT = 6                    # only last N messages go to the LLM
SAMPLE_PDF = "assets/sample.pdf"
ICON_PATH = "assets/documind_ai_icon.png"
BANNER_PATH = "assets/documind_ai_banner.png"
GITHUB_URL = "https://github.com/Gauravsharma-eng/documind-ai"
LINKEDIN_URL = "https://linkedin.com/in/gaurav-sharma-aa584a257"

# ---------------- ⚙️ PAGE CONFIG ----------------
try:
    page_icon = Image.open(ICON_PATH)
except Exception:
    page_icon = "🚀"

st.set_page_config(page_title="DocuMind AI", page_icon=page_icon, layout="centered")

st.markdown(
    """
    <style>
    .stApp { background:#0e1117; color: white; }
    .tagline { text-align:center; color:#b0b0b0; font-size:16px; margin-top:-6px; }
    .privacy { text-align:center; color:#7a8294; font-size:13px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------- 🔌 CACHED RESOURCES ----------------
@st.cache_resource
def get_client():
    return Groq(api_key=st.secrets["GROQ_API_KEY"])


@st.cache_resource(show_spinner="Loading AI model (first time only)...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


try:
    client = get_client()
except Exception:
    st.error("❌ GROQ_API_KEY is missing. Add it in Streamlit → Settings → Secrets.")
    st.stop()

# ---------------- 🧠 SESSION STATE ----------------
defaults = {
    "chat": [],
    "db": None,
    "summary": "",
    "doc_sig": None,
    "doc_info": "",
    "pending_q": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- 🛠️ HELPERS ----------------
def friendly_error(e: Exception) -> str:
    text = str(e).lower()
    if "429" in text or "rate" in text or "quota" in text:
        return "⏳ The AI server is busy right now. Please wait about 30 seconds and try again."
    if "api key" in text or "401" in text:
        return "🔑 API key problem. Please check the GROQ_API_KEY secret."
    return f"⚠️ Something went wrong: {e}"


def make_summary(text: str) -> str:
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "Provide a concise 3-bullet executive summary of this document excerpt.",
                },
                {"role": "user", "content": text},
            ],
            temperature=0.3,
        )
        return completion.choices[0].message.content
    except Exception as e:
        return friendly_error(e)


def index_pdf(path: str):
    """Load, split, embed and summarize a PDF. Returns (db, summary, pages, chunks)."""
    docs = PyPDFLoader(path).load()
    if len(docs) > MAX_PAGES:
        raise ValueError(f"This PDF has {len(docs)} pages. Please upload a PDF with up to {MAX_PAGES} pages.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = [c for c in splitter.split_documents(docs) if c.page_content.strip()]
    if not chunks:
        raise ValueError("No readable text found. This looks like a scanned PDF (images only).")

    # In-memory vector store with a unique name, so users never share data
    db = Chroma.from_documents(
        chunks,
        get_embeddings(),
        collection_name=f"doc_{uuid.uuid4().hex[:12]}",
    )
    summary = make_summary("\n".join(c.page_content for c in chunks[:6]))
    return db, summary, len(docs), len(chunks)


def load_document(path: str, name: str, sig: str):
    with st.spinner("🔍 Reading PDF, building index and writing summary..."):
        try:
            db, summary, pages, n_chunks = index_pdf(path)
        except ValueError as e:
            st.error(f"⚠️ {e}")
            return
        except Exception:
            st.error("⚠️ Could not read this PDF. Please try a different file.")
            return
    st.session_state.db = db
    st.session_state.summary = summary
    st.session_state.doc_sig = sig
    st.session_state.doc_info = f"{name} • {pages} pages • {n_chunks} chunks indexed"
    st.session_state.chat = []


def reset_all():
    st.session_state.chat = []
    st.session_state.summary = ""
    st.session_state.db = None
    st.session_state.doc_sig = None
    st.session_state.doc_info = ""


# ---------------- 🚀 HEADER ----------------
if os.path.exists(BANNER_PATH):
    st.image(BANNER_PATH, use_container_width=True)
else:
    st.title("DocuMind AI")

st.markdown(
    '<p class="tagline">Upload any PDF, get an instant summary, and ask questions with page-wise sources.</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------- 📂 UPLOAD / SAMPLE ----------------
uploaded_file = st.file_uploader("📂 Upload PDF", type="pdf")

if os.path.exists(SAMPLE_PDF):
    if st.button("✨ Try sample PDF (no upload needed)"):
        if st.session_state.doc_sig != "sample":
            load_document(SAMPLE_PDF, "Sample: Introduction to RAG", "sample")

if uploaded_file:
    sig = f"{uploaded_file.name}-{uploaded_file.size}"
    if sig != st.session_state.doc_sig:
        if uploaded_file.size > MAX_FILE_MB * 1024 * 1024:
            st.error(f"⚠️ File is larger than {MAX_FILE_MB} MB. Please upload a smaller PDF.")
        else:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp_path = tmp.name
                load_document(tmp_path, uploaded_file.name, sig)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)

if st.session_state.db is not None:
    st.success(f"✅ Ready: {st.session_state.doc_info}")

if st.session_state.summary:
    with st.expander("📌 Document Executive Summary", expanded=False):
        st.write(st.session_state.summary)

st.markdown(
    '<p class="privacy">🔒 Please don\'t upload sensitive or personal documents.</p>',
    unsafe_allow_html=True,
)

# ---------------- 💡 EXAMPLE QUESTIONS ----------------
if st.session_state.db is not None and not st.session_state.chat:
    st.caption("Try a question:")
    c1, c2, c3 = st.columns(3)
    examples = ["Summarize this document", "What are the key points?", "What are the main conclusions?"]
    for col, q in zip((c1, c2, c3), examples):
        if col.button(q, use_container_width=True):
            st.session_state.pending_q = q
            st.rerun()

# ---------------- 📜 CHAT HISTORY ----------------
for role, msg in st.session_state.chat:
    avatar = "🧑‍💻" if role == "user" else "🤖"
    st.chat_message("user" if role == "user" else "assistant", avatar=avatar).write(msg)

# ---------------- 💬 CHAT INPUT ----------------
has_doc = st.session_state.db is not None
query = st.chat_input(
    "Ask a question about your document..." if has_doc else "Upload a PDF or try the sample first",
    disabled=not has_doc,
)
if st.session_state.pending_q:
    query = st.session_state.pending_q
    st.session_state.pending_q = None

if query and has_doc:
    st.session_state.chat.append(("user", query))
    st.chat_message("user", avatar="🧑‍💻").write(query)

    # Retrieval
    results = st.session_state.db.similarity_search(query, k=TOP_K)
    citations = set()
    context_parts = []
    for doc in results:
        page_num = doc.metadata.get("page", 0) + 1
        citations.add(page_num)
        context_parts.append(f"[Page {page_num}]: {doc.page_content}")
    context = "\n".join(context_parts)

    system_prompt = (
        "You are DocuMind AI. Answer ONLY using the context below. "
        "If the answer is not in the context, reply: \"I couldn't find that in the document.\" "
        "Be precise and concise.\n\nContext:\n" + context
    )

    messages = [{"role": "system", "content": system_prompt}]
    for role, msg in st.session_state.chat[:-1][-HISTORY_LIMIT:]:
        messages.append({"role": "user" if role == "user" else "assistant", "content": msg})
    messages.append({"role": "user", "content": query})

    with st.chat_message("assistant", avatar="🤖"):
        try:
            stream_response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.2,
                stream=True,
            )

            def response_generator():
                for chunk in stream_response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content

            answer = st.write_stream(response_generator())

            if citations:
                citation_str = f"\n\n*📚 Source pages: {', '.join(map(str, sorted(citations)))}*"
                st.markdown(citation_str)
                answer += citation_str
        except Exception as e:
            answer = friendly_error(e)
            st.error(answer)

    st.session_state.chat.append(("bot", answer))
    st.rerun()

# ---------------- 📎 SIDEBAR ----------------
with st.sidebar:
    if os.path.exists(ICON_PATH):
        st.image(ICON_PATH, width=70)
    st.title("DocuMind AI")
    st.info("Built by **Gaurav Sharma**")
    st.markdown(f"[🔗 GitHub]({GITHUB_URL}) &nbsp;|&nbsp; [💼 LinkedIn]({LINKEDIN_URL})")

    st.markdown("**How it works**")
    st.caption("PDF → chunks → embeddings → ChromaDB → Groq LLM → answer with page sources")
    st.caption("Tech: Streamlit • LangChain • ChromaDB • Hugging Face • Groq")

    if st.session_state.chat:
        chat_export = "\n\n".join(
            f"{'YOU' if role == 'user' else 'DOCUMIND'}: {msg}" for role, msg in st.session_state.chat
        )
        st.download_button(
            label="📥 Download Chat History",
            data=chat_export,
            file_name="documind_chat_history.txt",
            mime="text/plain",
        )

    if st.session_state.chat or st.session_state.db is not None:
        if st.button("🗑️ Clear Chat & Document"):
            reset_all()
            st.rerun()
