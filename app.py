import os
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY", "")
LLM = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

client = genai.Client(api_key=API_KEY)


def friendly_error(e):
    text = str(e)
    if "429" in text:
        return "Daily free quota reached. Try again later or change the model."
    if "503" in text:
        return "The model is busy. Please wait a minute and try again."
    if "404" in text:
        return "Model name not found. Check the model names in app.py."
    return f"Something went wrong: {text}"


# 1. Chunking
def chunk_text(text, size=500, overlap=100):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


# 2. Embeddings (text -> numbers)
def embed(texts, task):
    vectors = []
    for i in range(0, len(texts), 50):
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[i:i + 50],
            config=types.EmbedContentConfig(task_type=task),
        )
        vectors += [e.values for e in res.embeddings]
    return np.array(vectors)


# 3. Retrieval (find the closest chunks)
def retrieve(question, chunks, vecs, top_k):
    q = embed([question], "RETRIEVAL_QUERY")[0]
    scores = vecs @ q / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(q))
    order = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in order]


# 4. Grounded answer (LLM sees only the retrieved context)
def ask_llm(question, found):
    context = "\n\n".join(chunk for score, chunk in found)
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}
Answer:"""
    response = client.models.generate_content(model=LLM, contents=prompt)
    return response.text


st.set_page_config(page_title="Chat With Your Documents", page_icon="📄")
st.title("📄 Chat With Your Documents")

st.sidebar.header("Settings")
chunk_size = st.sidebar.slider("Chunk size (characters)", 200, 1200, 500, 50)
overlap = st.sidebar.slider("Chunk overlap", 0, 300, 100, 20)
top_k = st.sidebar.slider("Chunks to retrieve", 1, 5, 3)
min_score = st.sidebar.slider("Minimum match score", 0.0, 1.0, 0.5, 0.05)

uploaded = st.file_uploader("Upload a PDF", type="pdf")

if uploaded:
    key = (uploaded.name, chunk_size, overlap)
    if st.session_state.get("doc_key") != key:
        with st.spinner("Reading and indexing the document..."):
            try:
                reader = PdfReader(uploaded)
                text = "\n".join((p.extract_text() or "") for p in reader.pages)
                if not text.strip():
                    st.error("No text found. This PDF may be scanned images.")
                    st.stop()
                chunks = chunk_text(text, chunk_size, overlap)
                st.session_state.chunks = chunks
                st.session_state.vecs = embed(chunks, "RETRIEVAL_DOCUMENT")
                st.session_state.doc_key = key
                st.session_state.messages = []
            except Exception as e:
                st.error(friendly_error(e))
                st.stop()
    st.success(f"Indexed {len(st.session_state.chunks)} chunks from {uploaded.name}")

    for m in st.session_state.get("messages", []):
        with st.chat_message(m["role"]):
            st.write(m["text"])

    question = st.chat_input("Ask a question about your document")
    if question:
        st.session_state.messages.append({"role": "user", "text": question})
        with st.chat_message("user"):
            st.write(question)

        try:
            results = retrieve(
                question, st.session_state.chunks, st.session_state.vecs, top_k
            )
            found = [(s, c) for s, c in results if s >= min_score]
            if not found:
                reply = "I don't know. Nothing relevant in the document."
            else:
                reply = ask_llm(question, found)
        except Exception as e:
            results, found, reply = [], [], friendly_error(e)

        st.session_state.messages.append({"role": "assistant", "text": reply})
        with st.chat_message("assistant"):
            st.write(reply)
            with st.expander("Sources and scores"):
                for score, chunk in results:
                    used = "used" if score >= min_score else "below threshold"
                    st.write(f"**{score:.2f}** ({used}): {chunk[:200]}...")
else:
    st.info("Upload a PDF to start.")