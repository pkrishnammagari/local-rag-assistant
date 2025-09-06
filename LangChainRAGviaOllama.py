import chromadb
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

# --- NEW IMPORTS for Contextual Compression ---
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

# --- Constants ---
DB_PATH = "chroma_db"
COLLECTION_NAME = "arxiv_papers_cs"
MODEL_NAME = "llama3"

# --- Main Conversational RAG Script ---
if __name__ == "__main__":
    # 1. Initialize Embeddings and base retriever
    embedding_function = SentenceTransformerEmbeddings(model_name="all-mpnet-base-v2")
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_function,
        collection_name=COLLECTION_NAME
    )
    base_retriever = vector_store.as_retriever(k=10) # Retrieve more docs (e.g., 10)
    print("Base retriever initialized.")

    # 2. Initialize the LLM
    llm = Ollama(model=MODEL_NAME)
    print(f"LLM initialized: {MODEL_NAME}")
    
    # 3. Create the compressor
    # The compressor uses an LLM to extract relevant parts of documents
    compressor = LLMChainExtractor.from_llm(llm)
    
    # 4. Create the Compression Retriever
    # This wraps the base retriever and the compressor
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
    print("Contextual Compression Retriever created.")

    # 5. Initialize Memory
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    print("Memory initialized.")

    # 6. Build the ConversationalRetrievalChain with the NEW retriever
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=compression_retriever, # Use the new compression retriever
        memory=memory,
        verbose=True 
    )
    print("Conversational RAG chain built successfully.")

    # --- 7. Start a Conversation! ---
    print("\n--- Starting conversation ---")
    
    # First question
    first_question = "What is Mixture-of-Experts?"
    print(f"User: {first_question}")
    result = qa_chain.invoke({"question": first_question})
    print(f"Assistant: {result['answer']}")

    print("\n" + "="*50 + "\n")

    # Follow-up question
    second_question = "Why is that useful?"
    print(f"User: {second_question}")
    result = qa_chain.invoke({"question": second_question})
    print(f"Assistant: {result['answer']}")