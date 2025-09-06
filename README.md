🤖 Local AI Research Assistant (RAG)
This project is a fully functional, conversational AI research assistant that runs 100% offline on a local machine. It uses a Retrieval-Augmented Generation (RAG) architecture to answer questions based on a specialized knowledge base of ~109 AI research papers from arXiv.

✨ Key Features
Conversational AI: Ask questions and have natural follow-up conversations thanks to built-in memory.

Local & Private: Powered by a local Llama 3 model running via Ollama. No data ever leaves your machine.

Source-Backed Answers: The assistant is grounded in a knowledge base of ~109 research papers, reducing hallucinations.

Advanced Retrieval: Uses a Multi-Query Retriever to handle complex, multi-part questions effectively.

Interactive UI: A simple and clean web interface built with Streamlit.

🛠️ Tech Stack
LLM: Llama 3 (via Ollama)

Framework: LangChain

Vector Database: ChromaDB

Embedding Model: all-mpnet-base-v2

UI: Streamlit

Core Language: Python

🚀 Setup & Installation
Clone the repository:

Bash

git clone <your-repo-url>
cd <repo-name>
Create a virtual environment and install dependencies:

Bash

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
Download Ollama and Llama 3:

Install Ollama.

Pull the Llama 3 model: ollama pull llama3

Create the Knowledge Base:

(Note: The data is not included in this repo). You will need to run the data acquisition and indexing scripts (download_papers.py, index_papers.py) to build your own chroma_db.

Run the application:

Start the Ollama server in a separate terminal: ollama serve

Run the Streamlit app: streamlit run app.py

