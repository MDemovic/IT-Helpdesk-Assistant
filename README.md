# Knowledge Base AI Assistant

A simple RAG-based IT helpdesk assistant that answers questions based on a knowledge base, runs locally and provides source citations.

## Tech Stack

- Python
- ChromaDB
- all-MiniLM-L6-v2 (embeddings)
- Llama 3.2 3B via Ollama

## Design Decisions

### Chunking

Since we don't have that many documents and they are already well structured, I didn't see a reason to use fixed-size chunking and risk cutting important information.

I considered three approaches: recursive splitting, document-structure-aware chunking and semantic chunking. Instead of choosing one, I let an AI agent analyze the documents and decide which approach makes the most sense.

### Embeddings and Vector Database

I chose ChromaDB because it is simple to set up and supports persistent storage. I embed both the title and content of each chunk to give the embedding model more context.

I separated indexing from retrieval so we don't have to generate document embeddings every time we ask a question.

### Retrieval

For now, I retrieve the top 3 most relevant chunks. Since the knowledge base is small, I don't think more complex retrieval methods are necessary at this stage.

### LLM

I chose Llama 3.2 3B because I was already familiar with Llama from my machine learning courses. It also allows the assistant to run locally without relying on external APIs.

### System Prompt

I adjusted the system prompt based on the answers I received during testing. The main goal was to prevent hallucinations, correct false assumptions and make sure the answers are supported by the knowledge base.

## How to Run

Install the dependencies:

    pip install chromadb ollama

Install Ollama and download the model:

    ollama pull llama3.2:3b

Index the knowledge base:

    python index.py

Run the assistant:

    python assistant.py

## Limitations

The model can still produce inconsistent or unnecessarily long answers. More systematic testing would be needed to evaluate its reliability.

Overall, I wanted to keep the implementation simple and readable rather than introduce complexity that might not be necessary for this use case.