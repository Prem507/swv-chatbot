import streamlit as st
import asyncio
import PyPDF2
import nltk
import numpy as np
import faiss

from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# NLTK setup
# -----------------------------
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# -----------------------------
# FILE PATHS
# -----------------------------
files = [
    r"D:\Desktop\CSV\AnnualHealthCheck.pdf",
    r"D:\Desktop\CSV\LeavePolicy.pdf",
    r"D:\Desktop\CSV\NoticePeriod.pdf",
    r"D:\Desktop\CSV\OfficeTime.pdf",
    r"D:\Desktop\CSV\Separation.pdf",
    r"D:\Desktop\CSV\Travel.pdf",
    r"D:\Desktop\CSV\USA_Employee_Handbook-Freely_Available.pdf"
]

# -----------------------------
# LOAD MODEL (cached globally)
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# LOAD & BUILD INDEX
# -----------------------------
@st.cache_data
def load_data():
    model = load_model()

    # 1. Extract text from PDFs
    documents = []
    for file in files:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        documents.append(text)

    # 2. Sentence tokenize
    sentences = []
    for doc in documents:
        sentences.extend(sent_tokenize(doc))

    # 3. Encode sentences
    sentence_embeddings = model.encode(sentences, show_progress_bar=False)

    # 4. Semantic chunking with overlap
    similarity_threshold = 0.7
    overlap_size = 1
    chunks = []
    current_chunk = [sentences[0]]

    for i in range(1, len(sentences)):
        sim = cosine_similarity(
            [sentence_embeddings[i - 1]],
            [sentence_embeddings[i]]
        )[0][0]

        if sim > similarity_threshold:
            current_chunk.append(sentences[i])
        else:
            chunks.append(" ".join(current_chunk))
            overlap_part = current_chunk[-overlap_size:]
            current_chunk = overlap_part + [sentences[i]]

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    # 5. Encode chunks & build FAISS index
    chunk_embeddings = model.encode(chunks, show_progress_bar=False)
    embeddings = np.array(chunk_embeddings).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return sentences, chunks, index, len(documents)

# -----------------------------
# ASYNC ANSWER
# -----------------------------
async def get_answer(query, chunks, index):
    model = load_model()

    query_embedding = model.encode([query])
    query_vector = np.array(query_embedding).astype("float32")

    top_k = 3
    distance_threshold = 100.0  # L2 distance: lower = more similar

    distances, indices = index.search(query_vector, top_k)

    if distances[0][0] > distance_threshold:
        return None

    results = []
    for i, idx in enumerate(indices[0]):
        dist = distances[0][i]
        if dist <= distance_threshold:
            results.append((chunks[idx], dist))

    return results if results else None

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="AI Document Q&A", layout="wide")

st.title("📄 AI Document Question Answering System")
st.caption("Powered by Semantic Chunking + FAISS + Sentence Transformers")

# Load once (with spinner on first load)
with st.spinner("🔄 Loading documents and building index..."):
    sentences, chunks, index, doc_count = load_data()

st.success(f"✅ Loaded {doc_count} documents → {len(sentences)} sentences → {len(chunks)} semantic chunks")

# Chat memory
if "chat" not in st.session_state:
    st.session_state.chat = []

# -----------------------------
# INPUT
# -----------------------------
query = st.text_input("Ask your question:", value="")

col1, col2 = st.columns(2)

with col1:
    ask = st.button("Ask")

with col2:
    clear = st.button("Clear Chat")

if clear:
    st.session_state.chat = []

# -----------------------------
# HANDLE QUESTION
# -----------------------------
if ask and query:
    with st.spinner("Thinking..."):
        results = asyncio.run(
            get_answer(query, chunks, index)
        )

    if results is None:
        answer = "❌ Sorry, I could not find an answer in the documents."
    else:
        answer = ""
        for i, (chunk_text, dist) in enumerate(results, 1):
            answer += f"**Result {i}:**\n{chunk_text}\n\n*(Distance Score: {dist:.4f})*\n\n"

    # Save to chat history
    st.session_state.chat.append(("You", query))
    st.session_state.chat.append(("Bot", answer))

    st.rerun()

# -----------------------------
# DISPLAY CHAT
# -----------------------------
st.subheader("💬 Conversation")

for role, text in st.session_state.chat:
    if role == "You":
        st.markdown(f"🟢 **You:** {text}")
    else:
        st.markdown(f"🔵 **Bot:** {text}")
        st.markdown("---")
