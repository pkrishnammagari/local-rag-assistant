import os
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
import shutil

# --- CONFIGURATION ---
DATA_PATH = "arxiv_papers" # Your folder with the 109 PDFs
CHROMA_PATH = "chroma" # Path to store ChromaDB

def load_documents():
    """Loads all PDF documents from the specified directory using PyMuPDFLoader."""
    all_files = os.listdir(DATA_PATH)
    pdf_files = [f for f in all_files if f.endswith('.pdf')]
    print(f"Found {len(pdf_files)} PDF files to load.")
    
    # Load each PDF using PyMuPDFLoader
    # This loader creates one document per page, preserving page context.
    documents = []
    for pdf_file in pdf_files:
        file_path = os.path.join(DATA_PATH, pdf_file)
        loader = PyMuPDFLoader(file_path)
        documents.extend(loader.load())
        
    return documents

def split_documents(documents):
    """Splits the loaded documents into smaller chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,  # Increased chunk size for more context
        chunk_overlap=150, # A bit of overlap to maintain connections
        length_function=len,
        is_separator_regex=False,
    )
    return text_splitter.split_documents(documents)

def main():
    """Main function to orchestrate the data ingestion process."""
    # 1. Clear out the old database if it exists
    if os.path.exists(CHROMA_PATH):
        print(f"Clearing existing database at {CHROMA_PATH}")
        shutil.rmtree(CHROMA_PATH)

    # 2. Load documents using the new, better loader
    print("Loading documents...")
    documents = load_documents()
    if not documents:
        print("No documents were loaded. Please check your DATA_PATH.")
        return

    # 3. Split the documents into chunks
    print("Splitting documents into chunks...")
    chunks = split_documents(documents)
    print(f"Created {len(chunks)} text chunks.")

    # 4. Create embeddings and store in ChromaDB
    print("Creating embeddings and storing in ChromaDB. This will take some time...")
    embedding_function = SentenceTransformerEmbeddings(model_name="all-mpnet-base-v2")
    
    vector_store = Chroma.from_documents(
        chunks, 
        embedding_function, 
        persist_directory=CHROMA_PATH
    )
    
    print("--------------------------------------------------")
    print(f"✅ Ingestion complete! Vector store created at {CHROMA_PATH}")
    print("--------------------------------------------------")


if __name__ == "__main__":
    main()