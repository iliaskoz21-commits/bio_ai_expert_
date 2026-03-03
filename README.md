# 🧬 Bio-RAG: Advanced Genomic Analysis Agent

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-f55036?style=for-the-badge&logo=groq&logoColor=white)

An enterprise-grade **Retrieval-Augmented Generation (RAG)** system tailored for Bioinformatics. This agent leverages **LangGraph** for stateful orchestration, allowing researchers to perform deep genomic analysis on FASTA sequences using high-speed inference.



## 🌟 Key Engineering Features
* **Stateful Orchestration:** Utilizes **LangGraph** (ReAct pattern) to manage complex logic loops and tool selection.
* **High-Speed Inference:** Integrated with **Groq** to utilize Llama 3.3 (70B) with sub-second latency.
* **Genomic Vector Store:** Implements **ChromaDB** with `HuggingFace` embeddings for semantic retrieval of DNA sub-sequences.
* **Bioinformatics Suite:** Native FASTA parsing and GC-content distribution analytics using **Biopython** and **Pandas**.
* **Containerized Deployment:** Fully Dockerized for consistent environments across development and production.

## 🏗️ System Architecture
The system follows a classic RAG pattern enhanced by agentic reasoning:
1.  **Ingestion:** FASTA files are parsed and chunked via `CharacterTextSplitter`.
2.  **Indexing:** Context-aware embeddings are stored in a local **ChromaDB** instance.
3.  **Reasoning:** The Agent (Llama 3.3) evaluates the user query to decide if it needs to query the **Vector Store** or perform **Web Search**.
4.  **Generation:** Synthesis of biological data into human-readable scientific insights.



## 🛠️ Tech Stack
* **Orchestration:** LangChain / LangGraph
* **LLM:** Llama 3.3 70B (via Groq API) / Local Support for Ollama
* **Vector DB:** ChromaDB
* **Data Science:** Pandas, Plotly, Biopython
* **Frontend:** Streamlit
* **DevOps:** Docker, Docker Compose

## 🚀 Quick Start

### Docker (Recommended)
The fastest way to deploy is using Docker Compose:
```bash
docker-compose up --build
App will be available at http://localhost:8501.

Manual Installation
Bash
# Install dependencies
pip install -r requirements.txt

# Set up your environment variables in a .env file:
# GROQ_API_KEY=your_groq_key_here

# Launch the dashboard
streamlit run bio_ai_expert.py