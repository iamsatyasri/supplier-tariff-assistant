import streamlit as st
import google.generativeai as genai
import os
import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer
from PyPDF2 import PdfReader
from docx import Document
from PIL import Image
import pytesseract
import fitz  # PyMuPDF for OCR fallback in PDFs
 
# ---------------------------
# CONFIGURE GEMINI
# ---------------------------
genai.configure(api_key="AIzaSyDRsL1A87ygxniJxh4uOufC88_aJ0gzg-o")  # replace with your real API key
 
# ---------------------------
# OCR SETUP
# ---------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
 
# ---------------------------
# FILE LOADERS (same as before)
# ---------------------------
def load_pdf_text(pdf_file):
    text = ""
    try:
        pdf_reader = PdfReader(pdf_file)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text() + " "
    except:
        pass
    if not text.strip():
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        for page in doc:
            pix = page.get_pixmap()
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text += pytesseract.image_to_string(img)
    return text.strip()
 
def load_docx_text(docx_file):
    doc = Document(docx_file)
    text = " ".join([para.text for para in doc.paragraphs])
    return text.strip()
 
def load_txt_text(txt_file):
    return txt_file.read().decode("utf-8").strip()
 
def load_csv_text(csv_file):
    df = pd.read_csv(csv_file)
    return df.to_string()
 
def load_file_text(file):
    if file.type == "application/pdf":
        return load_pdf_text(file)
    elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return load_docx_text(file)
    elif file.type == "text/plain":
        return load_txt_text(file)
    elif file.type == "text/csv":
        return load_csv_text(file)
    else:
        return None
 
# ---------------------------
# TEXT SPLITTER
# ---------------------------
def split_text(text, chunk_size=500):
    words = text.split()
    return [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
 
# ---------------------------
# EMBEDDINGS + FAISS
# ---------------------------
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
 
def build_vectorstore(chunks):
    embeddings = embed_model.encode(chunks)
    if embeddings.shape[0] == 0:
        return None, []
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    return index, chunks
 
def retrieve(query, index, chunks, top_k=3):
    q_emb = embed_model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [chunks[i] for i in I[0] if i < len(chunks)]
 
# ---------------------------
# STREAMLIT LAYOUT
# ---------------------------
st.set_page_config(page_title="Supply Chain Chatbot", layout="wide")
 
# Sidebar Upload
with st.sidebar:
    st.markdown("### 📂 Upload Files")
    uploaded_files = st.file_uploader(
        "Upload your files",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True
    )
    st.caption("Limit 200MB per file • PDF, DOCX, TXT, CSV")
    if st.button("Reset"):
        st.session_state.clear()
        st.experimental_rerun()
 
# Main
st.title("📦 Supply Chain Chatbot")
st.caption("Upload documents (PDF, DOCX, TXT, CSV) and ask questions about them.")
 
if uploaded_files:
    all_chunks = []
    for f in uploaded_files:
        file_text = load_file_text(f)
        if file_text:
            chunks = split_text(file_text)
            all_chunks.extend(chunks)
 
    if all_chunks:
        st.session_state['index'], st.session_state['chunks'] = build_vectorstore(all_chunks)
        if st.session_state['index'] is not None:
            st.success("✅ Documents indexed and ready!")
else:
    st.info("👆 Upload files from the sidebar to begin.")
 
# ---------------------------
# CHATBOT STYLE SECTION
# ---------------------------
if 'index' in st.session_state and st.session_state['index'] is not None:
    st.subheader("💬 Ask a Question")
 
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
 
    # Display existing conversation
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.chat_message("user").markdown(msg["content"])
        else:
            st.chat_message("assistant").markdown(msg["content"])
 
    # Chat input
    if prompt := st.chat_input("Enter your question:"):
        # Store user question
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").markdown(prompt)
 
        # Retrieve context and answer
        retrieved = retrieve(prompt, st.session_state['index'], st.session_state['chunks'])
        context = "\n\n".join(retrieved)
 
        if context.strip():
            model = genai.GenerativeModel("gemini-1.5-flash")
            response = model.generate_content(
                f"Answer the question using the context:\n\n{context}\n\nQuestion: {prompt}"
            )
            answer = response.text
        else:
            answer = "⚠️ No relevant text retrieved from the uploaded files."
 
        # Store bot answer
        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").markdown(answer)