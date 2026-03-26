import streamlit as st
import os
from PyPDF2 import PdfReader
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
#from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
#from langchain.chains import RetrievalQA

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import OpenAI

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Legal Document Review Assistant",
    layout="wide"
)

st.title("📄 Legal Document Review Assistant")
st.write("Upload a legal PDF, ask questions, or generate a summary.")

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Sidebar - API Key Input
# -----------------------------
st.sidebar.header("Configuration")

api_key = st.sidebar.text_input(
    "Enter your Google Gemini API Key",
    type="password"
)

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key

# -----------------------------
# Utility Functions
# -----------------------------
def extract_pdf_text(pdf_file):
    """Extract text from a PDF using PyPDF2"""
    reader = PdfReader(pdf_file)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text.strip()


def chunk_text(text):
    """Split text into chunks"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    return splitter.split_text(text)


def create_vector_store(chunks):
    """Create FAISS vector store from text chunks"""
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/embedding-001"
    )

    documents = [Document(page_content=chunk) for chunk in chunks]

    vector_store = FAISS.from_documents(
        documents=documents,
        embedding=embeddings
    )

    return vector_store


def get_qa_chain(vector_store):
    """Create RetrievalQA chain"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(search_kwargs={"k": 4}),
        chain_type="stuff",
        return_source_documents=False
    )

    return qa_chain


def generate_summary(vector_store):
    """Generate document summary"""
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.3
    )

    docs = vector_store.similarity_search("summarize the document", k=5)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
    You are a legal assistant.
    Summarize the following legal document.
    Focus on key obligations, durations, termination clauses, and risks.

    Document:
    {context}
    """

    response = llm.invoke(prompt)
    return response.content


# -----------------------------
# Session State Initialization
# -----------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "pdf_text" not in st.session_state:
    st.session_state.pdf_text = ""

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload a legal PDF document",
    type=["pdf"]
)

if uploaded_file and api_key:
    with st.spinner("Extracting text from PDF..."):
        text = extract_pdf_text(uploaded_file)

    if not text:
        st.error(
            "❌ No text could be extracted. "
            "This may be a scanned or encrypted PDF."
        )
    else:
        st.success("✅ Text extracted successfully!")

        st.session_state.pdf_text = text

        with st.expander("Preview Extracted Text"):
            st.text(text[:3000])

        with st.spinner("Processing document and building knowledge base..."):
            chunks = chunk_text(text)
            st.session_state.vector_store = create_vector_store(chunks)

        st.success("✅ Document indexed successfully!")

elif uploaded_file and not api_key:
    st.warning("⚠️ Please enter your Gemini API key in the sidebar.")

# -----------------------------
# Question Answering
# -----------------------------
st.header("Ask a Question")

question = st.text_input(
    "Enter your question about the document"
)

if st.button("Get Answer"):
    if not st.session_state.vector_store:
        st.error("❌ Please upload and process a document first.")
    elif not question:
        st.warning("⚠️ Please enter a question.")
    else:
        with st.spinner("Generating answer..."):
            qa_chain = get_qa_chain(st.session_state.vector_store)
            answer = qa_chain.run(question)

        st.subheader("Answer")
        st.write(answer)

# -----------------------------
# Summarization
# -----------------------------
st.header("Generate Document Summary")

if st.button("Generate Summary"):
    if not st.session_state.vector_store:
        st.error("❌ Please upload and process a document first.")
    else:
        with st.spinner("Generating summary..."):
            summary = generate_summary(st.session_state.vector_store)

        st.subheader("Summary")
        st.write(summary)
