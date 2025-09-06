import chromadb
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

# <<< NEW IMPORT for the Multi-Query Retriever >>>
from langchain.retrievers.multi_query import MultiQueryRetriever

# --- Constants ---
DB_PATH = "chroma_db"
COLLECTION_NAME = "arxiv_papers_cs"
MODEL_NAME = "llama3"

# --- Main Conversational RAG Script with Multi-Query ---
if __name__ == "__main__":
    # 1. Initialize Embeddings and base retriever (as before)
    embedding_function = SentenceTransformerEmbeddings(model_name="all-mpnet-base-v2")
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_function,
        collection_name=COLLECTION_NAME
    )
    base_retriever = vector_store.as_retriever(k=5) # Retrieve top 5 docs for each generated query
    print("Base retriever initialized.")

    # 2. Initialize the LLM
    llm = Ollama(model=MODEL_NAME)
    print(f"LLM initialized: {MODEL_NAME}")

    # <<< NEW: Set up the Multi-Query Retriever >>>
    # This uses the LLM to generate different versions of the user's question
    # to broaden the search.
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )
    print("Multi-Query Retriever created.")

    # 3. Initialize Memory
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    print("Memory initialized.")

    # 4. Build the ConversationalRetrievalChain with the NEW retriever
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=multi_query_retriever, # <<< USE THE NEW RETRIEVER HERE
        memory=memory,
        verbose=False 
    )
    print("Conversational RAG chain built successfully with Multi-Query.")

    # --- 5. Test the failed questions! ---
    print("\n--- Testing the previously failed questions ---")

    # First failed question
    question_1 = "Based on the Youtu-GraphRAG paper, what is Retrieval-Augmented Generation?"
    print(f"\nUser: {question_1}")
    result_1 = qa_chain.invoke({"question": question_1})
    print(f"Assistant: {result_1['answer']}")
    
    # Reset memory for the second, independent test
    qa_chain.memory.clear()
    
    print("\n" + "="*50 + "\n")

    # Second failed question
    question_2 = "How might the concept of 'Refusal Tokens' be applied to the security and governance of AI Agentic Systems, based on the papers provided?"
    print(f"User: {question_2}")
    result_2 = qa_chain.invoke({"question": question_2})
    print(f"Assistant: {result_2['answer']}")