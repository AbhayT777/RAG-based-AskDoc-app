"""
AskDoc — Document Q&A System
------------------------------
Endpoints:
  POST /upload  — upload a document, chunk, embed, build FAISS index
  POST /ask     — answer a question using the indexed document
  GET  /health  — health check for Render
"""

import os
import uuid
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
    TextLoader,
)
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

GROQ_API_KEY  = os.getenv("GROQ_API_KEY")
HF_TOKEN      = os.getenv("HF_TOKEN")
GROQ_MODEL    = "llama-3.1-8b-instant"
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 200
TOP_K_RESULTS = 6

SUPPORTED_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.ms-powerpoint": ".ppt",
    "text/plain": ".txt",
}

# In-memory store: doc_id → retriever
doc_store: dict = {}

# Lazy-loaded embedding model
_embedding_fn = None

def get_embedding():
    global _embedding_fn
    if _embedding_fn is None:
        from langchain_huggingface import HuggingFaceEndpointEmbeddings
        if not HF_TOKEN:
            raise HTTPException(status_code=500, detail="HF_TOKEN not set on server.")
        _embedding_fn = HuggingFaceEndpointEmbeddings(
            model="sentence-transformers/all-MiniLM-L6-v2",
            huggingfacehub_api_token=HF_TOKEN,
        )
    return _embedding_fn


# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────

app = FastAPI(title="AskDoc API")

# Serve index.html at root for local development
@app.get("/")
def root():
    return FileResponse("index.html")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def load_document(file_path: str, extension: str):
    """Load document using appropriate LangChain loader."""
    ext = extension.lower()
    if ext == ".pdf":
        return PyPDFLoader(file_path).load()
    elif ext in (".docx", ".doc"):
        return Docx2txtLoader(file_path).load()
    elif ext in (".pptx", ".ppt"):
        return UnstructuredPowerPointLoader(file_path).load()
    elif ext == ".txt":
        return TextLoader(file_path).load()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def build_retriever_from_docs(docs):
    """Chunk documents, embed, return FAISS retriever."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise HTTPException(status_code=422, detail="Document appears to be empty.")
    vector_store = FAISS.from_documents(chunks, get_embedding())
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K_RESULTS},
    )


def build_chain(retriever):
    """Build the RAG chain with Groq LLM."""
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY not set on server.")

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
        temperature=0.3,
    )

    prompt = PromptTemplate(
        template="""You are a helpful assistant answering questions about an uploaded document.

Use the document context below to answer the question as fully and helpfully as possible.
- If the answer is clearly stated, give it directly.
- If the answer is spread across the document, synthesize and summarize it.
- Only say "I don't know" if the topic is genuinely not mentioned in the document.
- Do NOT start your answer with phrases like "Based on the document," or "According to the document," — just answer directly.

Document context:
{context}

Question: {question}

Answer:""",
        input_variables=["context", "question"],
    )

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        RunnableParallel({
            "context":  retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        })
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ─────────────────────────────────────────────
# SCHEMAS
# ─────────────────────────────────────────────

class AskRequest(BaseModel):
    doc_id: str
    question: str

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    message: str

class AskResponse(BaseModel):
    answer: str


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Accepts an uploaded document, extracts text, builds FAISS index.
    Supported: PDF, DOCX, DOC, PPTX, PPT, TXT
    """
    # Validate file type
    content_type = file.content_type or ""
    filename = file.filename or ""
    extension = os.path.splitext(filename)[-1].lower()

    # Accept by extension if content_type is generic
    allowed_extensions = {".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt"}
    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'. Allowed: PDF, DOCX, DOC, PPTX, PPT, TXT"
        )

    # Save to temp file
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
            contents = await file.read()
            tmp.write(contents)
            tmp_path = tmp.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    # Load, chunk, embed
    try:
        docs = load_document(tmp_path, extension)
        retriever = build_retriever_from_docs(docs)
        doc_id = str(uuid.uuid4())
        doc_store[doc_id] = retriever
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process document: {str(e)}")
    finally:
        os.unlink(tmp_path)  # Clean up temp file

    return UploadResponse(
        doc_id=doc_id,
        filename=filename,
        message="Document uploaded and indexed successfully."
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(req: AskRequest):
    """
    Accepts a doc_id and question, runs the RAG chain, returns the answer.
    """
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    retriever = doc_store.get(req.doc_id)
    if not retriever:
        raise HTTPException(
            status_code=404,
            detail="Document not found. Please upload your document first."
        )

    chain = build_chain(retriever)
    try:
        answer = chain.invoke(req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM error: {str(e)}")

    return AskResponse(answer=answer)