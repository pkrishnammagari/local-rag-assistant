import os
import re
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm

# --- Constants ---
PDF_DIRECTORY = "arxiv_papers"
DB_PATH = "chroma_db"
COLLECTION_NAME = "arxiv_papers_cs"

# --- Functions (unchanged) ---
def clean_text(raw_text):
    # ... (same as before)
    text = raw_text.replace('ﬁ', 'fi').replace('ﬂ', 'fl')
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'(?<![.!?>\n])\n(?![A-Z\s\n])', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()

def extract_pdf_data(pdf_path):
    # ... (same as before)
    try:
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        title = metadata.get('title', 'Unknown Title')
        cleaned_text = clean_text("".join([page.get_text() for page in doc]))
        doc.close()
        return {"title": title, "text": cleaned_text, "source": os.path.basename(pdf_path)}
    except Exception as e:
        # Now we explicitly log the error here but let the main loop handle the counting
        print(f"\n!! SKIPPING file due to error: {pdf_path}\n   Reason: {e}")
        return None

# --- Main Indexing Script with Robust Counting ---
if __name__ == "__main__":
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    embedding_model = SentenceTransformer('all-mpnet-base-v2')
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, length_function=len
    )
    
    pdf_files = [f for f in os.listdir(PDF_DIRECTORY) if f.endswith(".pdf")]
    
    # <<< NEW: Initialize counters >>>
    successful_papers = 0
    failed_papers = 0
    
    print(f"Starting indexing for {len(pdf_files)} PDF files...")
    
    for pdf_file in tqdm(pdf_files, desc="Indexing Papers"):
        pdf_path = os.path.join(PDF_DIRECTORY, pdf_file)
        paper_data = extract_pdf_data(pdf_path)
        
        if not paper_data:
            # <<< NEW: Increment failed counter >>>
            failed_papers += 1
            continue
        
        chunks = text_splitter.split_text(paper_data["text"])
        embeddings = embedding_model.encode(chunks, show_progress_bar=False).tolist()
        metadatas = [{"title": paper_data["title"], "source": paper_data["source"]} for _ in chunks]
        ids = [f"{paper_data['source']}_{i}" for i in range(len(chunks))]
        
        collection.add(embeddings=embeddings, documents=chunks, metadatas=metadatas, ids=ids)
        
        # <<< NEW: Increment success counter >>>
        successful_papers += 1
    
    print("\n--- ✅ Indexing Complete ---")
    print("\n--- Summary Report ---")
    print(f"Total files found: {len(pdf_files)}")
    print(f"Successfully indexed papers: {successful_papers}")
    print(f"Failed/Skipped papers: {failed_papers}")
    
    total_documents = collection.count()
    print(f"\nTotal document chunks in the database: {total_documents}")