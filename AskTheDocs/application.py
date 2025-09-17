import streamlit as st
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFaceHub

# --- Configuration ---
DOCS_PATH = "docs.txt"  # Path to your documentation file

# --- Load and Embed Documents ---
@st.cache_resource
def load_vector_db():
    loader = TextLoader(DOCS_PATH)
    docs = loader.load()
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    splits = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(splits, embeddings)
    return db

# --- Streamlit UI ---
st.title("Ask The Docs: RAG AI Application")

st.markdown("Ask questions about your documentation using AI-powered retrieval and generation.")

query = st.text_input("Enter your question:")

if query:
    db = load_vector_db()
    retriever = db.as_retriever(search_kwargs={"k": 5})
    llm = HuggingFaceHub(
        repo_id="google/flan-t5-base",
        task="text2text-generation",
        model_kwargs={"temperature": 0.2, "max_length": 256}
    )
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    with st.spinner("Searching and generating answer..."):
        answer = qa_chain.run(query)
    st.markdown("**Answer:**")
    st.write(answer)