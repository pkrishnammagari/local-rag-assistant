import os
import re
import fitz
import chromadb
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- Constants ---
PDF_DIRECTORY = "arxiv_papers"
DB_PATH = "chroma_db"
COLLECTION_NAME = "arxiv_papers_cs"

# <<< NEW: Specify the exact filename of the new paper to add >>>
# Make sure you change this to the actual name of the file you downloaded.
NEW_PAPER_FILENAME = "Mixtral of Experts.pdf" 

# --- Re-usable functions (unchanged) ---
def clean_text(raw_text):
    text = raw_text.replace('ﬁ', 'fi').replace('ﬂ', 'fl')
    text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)
    text = re.sub(r'(?<![.!?>\n])\n(?![A-Z\s\n])', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\s{2,}', ' ', text)
    return text.strip()

def extract_pdf_data(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        title = metadata.get('title', 'Unknown Title')
        cleaned_text = clean_text("".join([page.get_text() for page in doc]))
        doc.close()
        return {"title": title, "text": cleaned_text, "source": os.path.basename(pdf_path)}
    except Exception as e:
        print(f"!! ERROR processing file '{pdf_path}': {e}")
        return None

# --- Main Targeted Indexing Script ---
if __name__ == "__main__":
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    embedding_model = SentenceTransformer('all-mpnet-base-v2')
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, length_function=len
    )
    
    # Process only the single, specified new file
    pdf_path = os.path.join(PDF_DIRECTORY, NEW_PAPER_FILENAME)
    
    if not os.path.exists(pdf_path):
        print(f"!! ERROR: File not found -> {pdf_path}")
        print("Please make sure the NEW_PAPER_FILENAME is correct and the file is in the 'arxiv_papers' directory.")
    else:
        print(f"Processing and indexing new paper: {NEW_PAPER_FILENAME}")
        
        paper_data = extract_pdf_data(pdf_path)
        
        if paper_data:
            chunks = text_splitter.split_text(paper_data["text"])
            embeddings = embedding_model.encode(chunks, show_progress_bar=True).tolist()
            metadatas = [{"title": paper_data["title"], "source": paper_data["source"]} for _ in chunks]
            ids = [f"{paper_data['source']}_{i}" for i in range(len(chunks))]
            
            collection.add(
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas,
                ids=ids
            )
            
            print(f"\n--- ✅ Successfully added {len(chunks)} chunks from '{NEW_PAPER_FILENAME}' to the database. ---")
            total_documents = collection.count()
            print(f"Total document chunks in the database is now: {total_documents}")