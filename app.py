import streamlit as st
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

# --- Caching Functions to Load Models Only Once ---

@st.cache_resource
def load_chain():
    """
    Loads all the components and builds the conversational RAG chain
    using the Multi-Query Retriever.
    """
    # 1. Initialize Embeddings and base retriever
    embedding_function = SentenceTransformerEmbeddings(model_name="all-mpnet-base-v2")
    vector_store = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embedding_function,
        collection_name=COLLECTION_NAME
    )
    base_retriever = vector_store.as_retriever(k=10) # Retrieve more docs for the multi-query

    # 2. Initialize the LLM
    llm = Ollama(model=MODEL_NAME)
    
    # <<< UPDATED: Set up the Multi-Query Retriever >>>
    # This is our most advanced retriever.
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )
    
    # 3. Initialize Memory
    memory = ConversationBufferMemory(
        memory_key="chat_history", 
        return_messages=True,
        output_key='answer'
    )

    # 4. Build the ConversationalRetrievalChain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=multi_query_retriever, # <<< USE THE MULTI-QUERY RETRIEVER
        memory=memory,
        return_source_documents=True
    )
    
    return chain

# --- Streamlit App ---

st.title("🤖 AI Research Assistant")
st.write("Ask me questions about the latest research in Large Language Models!")

if "messages" not in st.session_state:
    st.session_state.messages = []

# Load the RAG chain
rag_chain = load_chain()

# Display past messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user input
if prompt := st.chat_input("What is your question?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get assistant's response
    with st.spinner("Thinking..."):
        result = rag_chain.invoke({"question": prompt})
        response = result["answer"]
        
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)