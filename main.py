import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

# Check if GROQ_API_KEY is available
if not os.getenv("GROQ_API_KEY"):
    print("Warning: GROQ_API_KEY not found in environment variables.")
    print("Please set up a .env file with your Groq API key to test the full functionality.")
    print("The UI will still load for testing purposes.")

app = FastAPI(title="RAG Application")

# Allowed file extensions for upload
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

# --------------- state ---------------
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

VECTOR_STORE_DIR = Path("vector_store")
VECTOR_STORE_DIR.mkdir(exist_ok=True)

vector_store = None  # will hold the FAISS index after upload
uploaded_files = []  # track uploaded files for multiple document support

# Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# --------------- helpers ---------------

def load_document(file_path: str):
    """Load a PDF or text file and return LangChain Documents."""
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path)
    else:
        raise ValueError("Unsupported file type")
    
    return loader.load()


def build_vector_store(documents):
    """Split documents into chunks and build a FAISS vector store."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Save vector store to disk for persistence
    vector_store.save_local(str(VECTOR_STORE_DIR / "faiss_index"))
    
    return vector_store

def load_vector_store():
    """Load existing vector store from disk if it exists."""
    if (VECTOR_STORE_DIR / "faiss_index.faiss").exists():
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_store = FAISS.load_local(str(VECTOR_STORE_DIR / "faiss_index"), embeddings, allow_dangerous_deserialization=True)
        return vector_store
    return None

def add_documents_to_store(new_documents, existing_store=None):
    """Add new documents to existing vector store or create new one."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = text_splitter.split_documents(new_documents)
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if existing_store:
        # Add to existing store
        existing_store.add_documents(chunks)
        # Save updated store
        existing_store.save_local(str(VECTOR_STORE_DIR / "faiss_index"))
        return existing_store
    else:
        # Create new store
        vector_store = FAISS.from_documents(chunks, embeddings)
        vector_store.save_local(str(VECTOR_STORE_DIR / "faiss_index"))
        return vector_store


def get_qa_chain(store):
    """Create a RetrievalQA chain from the vector store."""
    llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0)
    
    # Custom prompt template to guide the LLM's response
    template = """Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer. 
    Use three sentences maximum and keep the answer as concise as possible.
    
    Context: {context}
    
    Question: {question}
    
    Helpful Answer:"""
    
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    
    qa_chain = RetrievalQA.from_chain_type(
        llm, 
        chain_type="stuff", 
        retriever=store.as_retriever(),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    
    return qa_chain

# --------------- routes ---------------

@app.get("/", response_class=HTMLResponse)
async def home():
    return Path("static/index.html").read_text()

class QueryRequest(BaseModel):
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    global vector_store, uploaded_files
    
    # Input validation - check file extension
    file_extension = Path(file.filename).suffix.lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}"
        )
    
    # Check if file already exists
    file_path = UPLOAD_DIR / file.filename
    if file_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"File '{file.filename}' already exists. Please use a different filename or delete the existing file first."
        )
    
    # Save file
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    
    # Load and process documents
    documents = load_document(str(file_path))
    
    # Add metadata to documents
    for doc in documents:
        doc.metadata["source_file"] = file.filename
    
    # Add to existing vector store or create new one
    vector_store = add_documents_to_store(documents, vector_store)
    uploaded_files.append(file.filename)
    
    return {
        "message": f"Document '{file.filename}' uploaded and processed successfully",
        "total_documents": len(uploaded_files),
        "document_list": uploaded_files
    }

@app.post("/query")
async def query_document(req: QueryRequest):
    global vector_store
    
    # Try to load vector store if it doesn't exist
    if vector_store is None:
        vector_store = load_vector_store()
        if vector_store is None:
            raise HTTPException(status_code=400, detail="No document uploaded yet")
    
    qa_chain = get_qa_chain(vector_store)
    result = qa_chain({"query": req.question})
    
    # Extract answer and source documents from the structured response
    answer = result.get("result", "No answer found.")
    source_documents = result.get("source_documents", [])
    
    # Format source documents for frontend
    sources = []
    for doc in source_documents:
        sources.append({
            "content": doc.page_content,
            "metadata": doc.metadata
        })
    
    return {
        "answer": answer,
        "sources": sources,
        "total_documents": len(uploaded_files)
    }

@app.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    global uploaded_files
    
    # Try to load vector store to check if there are persisted documents
    if not uploaded_files:
        vector_store = load_vector_store()
        if vector_store:
            # If vector store exists but uploaded_files is empty, 
            # it means we're loading from a previous session
            uploaded_files = ["legacy_documents"]  # Placeholder for existing docs
    
    return {
        "documents": uploaded_files,
        "total_count": len(uploaded_files)
    }

@app.delete("/documents/{filename}")
async def delete_document(filename: str):
    """Delete a specific document and update the vector store."""
    global vector_store, uploaded_files
    
    # Check if file exists
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found")
    
    # Delete the file
    file_path.unlink()
    
    # Remove from uploaded_files list
    if filename in uploaded_files:
        uploaded_files.remove(filename)
    
    # Rebuild vector store with remaining documents
    if uploaded_files:
        all_documents = []
        for remaining_file in uploaded_files:
            if remaining_file != "legacy_documents":  # Skip placeholder
                docs = load_document(str(UPLOAD_DIR / remaining_file))
                for doc in docs:
                    doc.metadata["source_file"] = remaining_file
                all_documents.extend(docs)
        
        if all_documents:
            vector_store = build_vector_store(all_documents)
        else:
            # No documents left, clean up vector store
            vector_store = None
            if (VECTOR_STORE_DIR / "faiss_index.faiss").exists():
                (VECTOR_STORE_DIR / "faiss_index.faiss").unlink()
            if (VECTOR_STORE_DIR / "faiss_index.pkl").exists():
                (VECTOR_STORE_DIR / "faiss_index.pkl").unlink()
    else:
        # No documents left
        vector_store = None
        # Clean up vector store files
        if (VECTOR_STORE_DIR / "faiss_index.faiss").exists():
            (VECTOR_STORE_DIR / "faiss_index.faiss").unlink()
        if (VECTOR_STORE_DIR / "faiss_index.pkl").exists():
            (VECTOR_STORE_DIR / "faiss_index.pkl").unlink()
    
    return {"message": f"Document '{filename}' deleted successfully"}

# Initialize vector store on startup if it exists
@app.on_event("startup")
async def startup_event():
    global vector_store, uploaded_files
    vector_store = load_vector_store()
    if vector_store:
        # Check what files exist in uploads directory
        existing_files = [f.name for f in UPLOAD_DIR.iterdir() if f.is_file()]
        uploaded_files = existing_files if existing_files else ["legacy_documents"]