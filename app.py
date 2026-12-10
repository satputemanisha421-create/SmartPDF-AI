
import streamlit as st
from pypdf import PdfReader
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import faiss
import os
import hashlib

load_dotenv()

st.set_page_config(
    page_title="SmartPDF AI",
    page_icon="📚",
    layout="wide"
)

# ---------------- PREMIUM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1b, #11172c, #19152e);
    color: #f1f5f9;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.hero {
    background: linear-gradient(120deg, #312e81, #4f46e5, #7c3aed);
    padding: 35px;
    border-radius: 24px;
    margin-bottom: 25px;
    box-shadow: 0 10px 40px rgba(79,70,229,0.2);
}
.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}
.hero p {
    color: #e0e7ff;
    font-size: 17px;
}
.section-card {
    background: #151d35;
    border: 1px solid #283454;
    padding: 22px;
    border-radius: 18px;
    margin-bottom: 18px;
}
.answer {
    background: #18243e;
    border-left: 4px solid #8b5cf6;
    padding: 20px;
    border-radius: 12px;
}
div.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 600;
    width: 100%;
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #7c3aed, #6366f1);
    color: white;
    border: 1px solid #a78bfa;
}
[data-testid="stMetric"] {
    background: #151d35;
    border: 1px solid #283454;
    padding: 18px;
    border-radius: 15px;
}
h1, h2, h3 {
    color: #f8fafc;
}
.stTextInput input {
    background: #151d35;
    color: white;
    border-radius: 10px;
}
footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- API ----------------

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key missing. Please check your .env file.")
    st.stop()

client = Groq(api_key=api_key)

# ---------------- MODEL ----------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- SESSION STATE ----------------

defaults = {
    "chat_history": [],
    "summary": "",
    "mcqs": "",
    "pdf_hash": ""
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📚 SmartPDF AI</h1>
    <p>Your intelligent document assistant.</p>
    <p>Upload PDFs, explore concepts, generate summaries and ask questions with AI.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ✨ SmartPDF AI")
    st.caption("Your personal AI document assistant")

    st.divider()

    st.markdown("### Features")
    st.write("📄 Smart PDF Reader")
    st.write("🔍 Semantic Search")
    st.write("🤖 AI Question Answering")
    st.write("📝 Instant Summary")
    st.write("🎓 Study Question Generator")

    st.divider()

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("Powered by Groq AI + Sentence Transformers")

# ---------------- PDF UPLOAD ----------------

st.markdown("## 📂 Upload Your Document")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Upload a text-based PDF to start using SmartPDF AI."
)

if not uploaded_file:
    st.info("👆 Upload a PDF to unlock your AI document assistant.")

    st.markdown("""
    ### What you can do with SmartPDF AI
    - Understand long documents quickly
    - Ask questions in natural language
    - Generate summaries
    - Find answers with source page references
    - Prepare study questions from your notes
    """)
    st.stop()

# ---------------- PROCESS PDF ----------------

try:
    pdf_bytes = uploaded_file.getvalue()
    current_hash = hashlib.md5(pdf_bytes).hexdigest()

    # Reset previous document's chat and outputs
    if st.session_state.pdf_hash != current_hash:
        st.session_state.chat_history = []
        st.session_state.summary = ""
        st.session_state.mcqs = ""
        st.session_state.pdf_hash = current_hash

    reader = PdfReader(uploaded_file)

    chunks = []
    chunk_pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        for start in range(0, len(text), 600):
            chunk = text[start:start + 600]

            if chunk.strip():
                chunks.append(chunk)
                chunk_pages.append(page_num)

    if not chunks:
        st.error("No readable text found. This may be a scanned PDF.")
        st.info("Try uploading a text-based PDF.")
        st.stop()

    # ---------------- DOCUMENT DASHBOARD ----------------

    st.success(f"Successfully loaded: {uploaded_file.name}")

    col1, col2, col3 = st.columns(3)

    col1.metric("📄 Total Pages", len(reader.pages))
    col2.metric("🧩 Text Chunks", len(chunks))
    col3.metric("📝 Extracted Characters", sum(len(c) for c in chunks))

    with st.expander("📖 Preview Document Text"):
        st.write("\n\n".join(chunks[:3]))

    # ---------------- SEMANTIC SEARCH ----------------

    with st.spinner("🧠 Preparing semantic search..."):
        model = load_embedding_model()

        embeddings = model.encode(
            chunks,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

    st.success("Semantic search is ready!")

    # ---------------- SUMMARY ----------------

    st.markdown("## 📝 AI Document Summary")

    if st.button("✨ Generate Summary", key="summary_btn"):

        summary_context = "\n\n".join(chunks[:12])

        with st.spinner("AI is reading your document and creating a summary..."):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a helpful document summarizer. "
                                "Summarize the provided PDF text in simple English. "
                                "Give a short overview, key points and important concepts. "
                                "Do not invent information."
                            )
                        },
                        {
                            "role": "user",
                            "content": summary_context[:10000]
                        }
                    ],
                    max_tokens=900
                )

                st.session_state.summary = response.choices[0].message.content

            except Exception as e:
                st.error(f"Summary Error: {e}")

    if st.session_state.summary:
        st.markdown(
            '<div class="answer">',
            unsafe_allow_html=True
        )
        st.markdown(st.session_state.summary)
        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            "📥 Download Summary",
            data=st.session_state.summary,
            file_name="SmartPDF_Summary.txt",
            mime="text/plain"
        )

    st.divider()

    # ---------------- STUDY MODE ----------------

    st.markdown("## 🎓 AI Study Mode")
    st.caption("Generate important questions from your uploaded PDF.")

    if st.button("🧠 Generate Study Questions", key="mcq_btn"):

        study_context = "\n\n".join(chunks[:12])

        with st.spinner("Generating important study questions..."):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-oss-120b",
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Create 5 important multiple-choice questions "
                                "from the provided PDF. Each question must have "
                                "4 options (A, B, C, D), the correct answer, and "
                                "a short explanation. Use only the given content."
                            )
                        },
                        {
                            "role": "user",
                            "content": study_context[:10000]
                        }
                    ],
                    max_tokens=1200
                )

                st.session_state.mcqs = response.choices[0].message.content

            except Exception as e:
                st.error(f"Study Mode Error: {e}")

    if st.session_state.mcqs:
        st.markdown(
            '<div class="answer">',
            unsafe_allow_html=True
        )
        st.markdown(st.session_state.mcqs)
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ---------------- AI CHAT ----------------

    st.markdown("## 💬 Ask SmartPDF AI")
    st.caption("Ask any question about your uploaded document.")

    with st.form("question_form"):
        question = st.text_input(
            "Your Question",
            placeholder="Explain the main concept in simple words..."
        )

        ask_button = st.form_submit_button("🤖 Ask SmartPDF AI")

    if ask_button:

        if not question.strip():
            st.warning("Please enter a question.")

        else:
            with st.spinner("Searching document and generating answer..."):
                try:
                    query_embedding = model.encode(
                        [question],
                        convert_to_numpy=True,
                        normalize_embeddings=True
                    ).astype("float32")

                    scores, indices = index.search(
                        query_embedding,
                        min(4, len(chunks))
                    )

                    context = ""
                    source_pages = set()

                    for idx in indices[0]:
                        if idx >= 0:
                            context += chunks[idx] + "\n\n"
                            source_pages.add(chunk_pages[idx])

                    response = client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "You are SmartPDF AI, an intelligent PDF assistant. "
                                    "Answer using only the provided PDF context. "
                                    "Explain in simple language. If the answer is missing, "
                                    "say it is not available in the document. "
                                    "Do not invent facts."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"PDF Context:\n{context}\n\n"
                                    f"Question: {question}"
                                )
                            }
                        ],
                        max_tokens=900
                    )

                    answer = response.choices[0].message.content

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "pages": sorted(source_pages)
                    })

                except Exception as e:
                    st.error(f"AI Error: {e}")

    # ---------------- CHAT HISTORY ----------------

    st.markdown("## 💭 Conversation History")

    if not st.session_state.chat_history:
        st.info("Your questions and AI answers will appear here.")

    for chat in reversed(st.session_state.chat_history):

        with st.container(border=True):
            st.markdown("#### 👤 You")
            st.write(chat["question"])

            st.markdown("#### 🤖 SmartPDF AI")
            st.markdown(
                '<div class="answer">',
                unsafe_allow_html=True
            )
            st.markdown(chat["answer"])
            st.markdown("</div>", unsafe_allow_html=True)

            st.caption(
                "📄 Source Pages: "
                + ", ".join(map(str, chat["pages"]))
            )

except Exception as e:
    st.error(f"PDF Processing Error: {e}")
