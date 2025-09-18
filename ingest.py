import os
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS

def ingest_data():
    """
    Ingests PDF data, chunks it, creates embeddings, and stores it in a FAISS vector store.
    """
    # Load document sources
    with open('data/sources.json', 'r') as f:
        sources = json.load(f)

    documents = []
    for source in sources:
        loader = PyPDFLoader(f"data/industrial-safety-pdfs/{source['file']}")
        documents.extend(loader.load())

    # Chunk the documents
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunked_docs = text_splitter.split_documents(documents)

    # Generate embeddings
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create and save the FAISS vector store
    db = FAISS.from_documents(chunked_docs, embeddings)
    db.save_local("faiss_index")

if __name__ == "__main__":
    ingest_data()
    print("Data ingestion complete. FAISS index created.")