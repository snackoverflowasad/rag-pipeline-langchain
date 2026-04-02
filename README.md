# LangChain RAG QnA

This project demonstrates a Retrieval-Augmented Generation (RAG) workflow built with LangChain. It shows how to load documents from different sources, split them into chunks, convert the chunks into embeddings, store them in a vector database, retrieve relevant context, and generate grounded answers with an LLM.

The codebase is organized around two notebooks:

- `rag.ipynb` focuses on document ingestion, chunking, embeddings, and similarity search.
- `chain.ipynb` extends that foundation into a full retrieval-and-answering pipeline.

## What This Project Does

The main goal is to answer user questions using information stored in external documents rather than relying only on the model's internal knowledge. That makes the responses more accurate, more explainable, and easier to update when the source material changes.

In practice, the workflow is:

1. Load documents from text, PDF, or web sources.
2. Split large documents into smaller chunks.
3. Turn each chunk into an embedding.
4. Store the embeddings in a vector database.
5. Retrieve the most relevant chunks for a query.
6. Pass the retrieved context to a chat model.
7. Generate an answer based on the retrieved content.

## Why RAG Is Useful

RAG is a strong fit for document question answering because it separates knowledge storage from language generation. Instead of fine-tuning a model every time the content changes, you can update the document collection and rebuild the index.

That gives you several benefits:

- Better grounding in source material.
- Lower risk of hallucinated answers.
- Easier updates when documents change.
- A clearer path to source tracing and debugging.

## Repository Structure

The relevant files in this folder are:

- `rag.ipynb` - end-to-end vector search and ingestion examples.
- `chain.ipynb` - retrieval chain and question answering example.
- `data/` - local source files used by the notebooks.
- `requirement.txt` - Python dependencies needed to run the notebooks.

## Notebook Walkthrough

### `rag.ipynb`

This notebook demonstrates the raw RAG building blocks.

#### 1. Loading text data

The notebook starts with a local text file loaded through LangChain's `TextLoader`.

This is useful when your source data is already stored in plain text and you want a simple way to convert it into LangChain `Document` objects.

#### 2. Loading web content

It also shows how to pull content from a webpage using `WebBaseLoader` with BeautifulSoup filtering.

This pattern is useful when you want to index a blog post, documentation page, or knowledge article.

#### 3. Loading PDFs

The notebook uses `PyPDFLoader` to extract content from a resume PDF.

PDF loading is especially common in document assistants, internal knowledge bots, and resume-analysis workflows.

#### 4. Splitting documents

Large documents are split with `RecursiveCharacterTextSplitter`.

The notebook uses a chunk size of 1000 characters and an overlap of 200 characters. That overlap helps preserve context when important information spans chunk boundaries.

#### 5. Creating embeddings and a vector store

The chunks are embedded with `OpenAIEmbeddings` and stored in FAISS.

FAISS is a local similarity-search engine that works well for experimentation and smaller document collections.

#### 6. Running similarity search

The notebook ends with a simple semantic search query.

This verifies that the most relevant chunk can be retrieved for a given question or keyword.

### `chain.ipynb`

This notebook takes the indexed documents and turns them into a retrieval-based Q&A chain.

#### 1. Load and split the resume

The resume PDF is loaded and split into chunks using the same chunking strategy as the first notebook.

#### 2. Build embeddings and the FAISS index

The chunks are embedded and indexed so they can be searched semantically.

#### 3. Convert the vector store into a retriever

The vector store is wrapped as a retriever, which returns the most relevant chunks for each query.

#### 4. Define the prompt

A `ChatPromptTemplate` is used to instruct the model to answer only from the provided context.

This is one of the most important parts of a RAG system because it reduces unsupported answers and keeps the model focused on retrieved evidence.

#### 5. Configure the chat model

The notebook uses `ChatOpenAI` as the model interface.

#### 6. Build the document chain

`create_stuff_documents_chain` combines the retrieved chunks into the prompt context.

#### 7. Build the retrieval chain

`create_retrieval_chain` connects the retriever and the document chain into a single pipeline.

At this point, the notebook can answer questions like:

- What is the person's name?
- What is the CGPA mentioned in the resume?
- What skills or experience are listed?

## Dependencies

The project dependencies are listed in `requirement.txt`.

Important packages include:

- `langchain-openai` for OpenAI chat models and embeddings.
- `langchain-core` for the core LangChain abstractions.
- `langchain-community` for loaders, embeddings, and vector stores.
- `langchain-classic` for chain helpers.
- `faiss-cpu` for local vector search.
- `pypdf` for PDF parsing.
- `python-dotenv` for environment variable loading.
- `streamlit` if you want to build a UI on top of the pipeline.
- `uvicorn` and `langserve` if you want to expose the chain as a service.

Note: the dependency file is named `requirement.txt` in this repository.

## Setup

### 1. Create and activate a virtual environment

Use your preferred Python environment manager. For example:

```bash
python -m venv .venv
.venv\\Scripts\\activate
```

### 2. Install dependencies

```bash
pip install -r requirement.txt
```

### 3. Configure environment variables

Create a `.env` file in this folder and add your API key:

```env
OPENAI_API_KEY=your_api_key_here
```

The notebooks call `load_dotenv()` and read `OPENAI_API_KEY` from the environment.

### 4. Open the notebooks

Launch Jupyter, VS Code notebooks, or another notebook environment and run:

- `rag.ipynb`
- `chain.ipynb`

## How to Use the Notebooks

### For experimentation

Start with `rag.ipynb` if you want to understand the low-level pipeline.

It is the best place to inspect:

- how documents are loaded,
- how chunks are created,
- how embeddings are generated,
- and how similarity search behaves.

### For question answering

Use `chain.ipynb` if you want the full retrieval-and-generation flow.

It shows how to:

- retrieve relevant context for a query,
- build a prompt around that context,
- and generate an answer with a chat model.

## Example Use Cases

This project can be adapted for:

- Resume Q&A.
- Internal policy assistants.
- Knowledge base chatbots.
- Research document search.
- Web article summarization and retrieval.
- Small-scale semantic search applications.

## Best Practices

### Chunking

Chunk size and overlap strongly affect retrieval quality. Too-large chunks can reduce precision, while too-small chunks can lose context.

### Retrieval

Always inspect what the retriever returns before trusting the final answer. Retrieval quality is the foundation of RAG quality.

### Prompting

Instruct the model to answer only from the provided context when possible. That keeps the output grounded.

### Environment Management

Keep API keys out of the notebook and store them in environment variables instead.

### Debugging

If answers look wrong, check these first:

- whether the right documents were loaded,
- whether chunking is too aggressive,
- whether the retriever is returning relevant results,
- whether the prompt is constraining the model properly.

## Possible Improvements

This project can be extended in several directions:

- Persist the FAISS index to disk.
- Add metadata-based filtering.
- Use reranking for better retrieval quality.
- Add source citations in the final response.
- Build a Streamlit interface.
- Expose the chain through LangServe.
- Add evaluation scripts for answer quality.
- Support multiple document types in a single index.

## Summary

This repository is a compact but practical example of a LangChain-based RAG system. It shows the full lifecycle from document ingestion to chunking, embedding, retrieval, and answer generation. That makes it a good starting point for building document assistants, semantic search tools, and domain-specific chat applications.
<div align="center">

**Built with ❤️ by [Asad Hussain](https://www.asadhussain.in/)**

[![GitHub](https://img.shields.io/badge/GitHub-snackoverflowasad-181717?style=for-the-badge&logo=github)](https://github.com/snackoverflowasad)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Asad%20Hussain-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/asad-hussain-765502319/)
[![Portfolio](https://img.shields.io/badge/Portfolio-asadhussain.in-FF5722?style=for-the-badge&logo=google-chrome&logoColor=white)](https://www.asadhussain.in/)

</div>