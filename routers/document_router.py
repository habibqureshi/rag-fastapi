from fastapi import APIRouter, Depends, UploadFile, File, Form
from sqlalchemy.orm import Session
from typing import Optional

from custom_logger import get_logger_no_request
from database import get_sync_db
from rag.config import get_embedder_dep, get_llm_dep, get_vector_store_dep, get_reranker_dep
from rag.embeddings.base import BaseEmbedder
from rag.llm.base import BaseLLM
from rag.reranker.base import BaseReranker
from rag.retriever.retriever import retrieve, query_with_llm, rerank_results
from rag.vectorstore.base import BaseVectorStore
from schemas.document_schema import (
    DocumentCreate,
    DocumentResponse,
    QueryRequest,
    RAGResponse,
    SearchResponse,
)
from services.document_service import (
    ingest_document,
    ingest_file,
    get_documents,
    get_document_by_id,
    delete_document,
)

logger = get_logger_no_request(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

from services.current_user_service import get_current_user

@router.post(
    "/",
    response_model=DocumentResponse,
    dependencies=[Depends(get_current_user)]
)
def create_document(
    payload: DocumentCreate,
    db: Session = Depends(get_sync_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
    store: BaseVectorStore = Depends(get_vector_store_dep),
):
    """Ingest a document from JSON text content.

    Requires Bearer Token authentication.
    """
    return ingest_document(
        text=payload.content,
        title=payload.title,
        source=payload.source,
        category=payload.category,
        db=db,
        embedder=embedder,
        store=store,
    )


@router.post("/upload", response_model=DocumentResponse)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    source: Optional[str] = Form(None),
    category: Optional[str] = Form(None),
    db: Session = Depends(get_sync_db),
    embedder: BaseEmbedder = Depends(get_embedder_dep),
    store: BaseVectorStore = Depends(get_vector_store_dep),
    split_mode: Optional[str] = Form("recursive", description="The splitting mode to use for the document"),
):  
    """Ingest a document from an uploaded file (PDF, DOCX, TXT, etc.)."""
    return await ingest_file(
        file=file,
        title=title,
        source=source,
        category=category,
        db=db,
        embedder=embedder,
        store=store,
        split_mode=split_mode,
    )


@router.post("/query", response_model=RAGResponse)
def rag_query(
    payload: QueryRequest,
    embedder: BaseEmbedder = Depends(get_embedder_dep),
    store: BaseVectorStore = Depends(get_vector_store_dep),
    llm: BaseLLM = Depends(get_llm_dep),
    reranker: BaseReranker = Depends(get_reranker_dep),
):
    """Full RAG query: [expand →] hybrid retrieve [→ rerank] → LLM answer."""
    return query_with_llm(
        query=payload.query,
        k=payload.k,
        category=payload.category,
        title=payload.title,
        source=payload.source,
        document_id=payload.document_id,
        split_mode=payload.split_mode,
        embedder=embedder,
        store=store,
        llm=llm,
        reranker=reranker,
        use_hybrid=payload.use_hybrid,
        use_reranking=payload.use_reranking,
        use_query_expansion=payload.use_query_expansion,
        n_expansions=payload.n_expansions,
    )


@router.get("/search", response_model=SearchResponse)
def search_documents(
    query: str,
    document_id: Optional[int] = None,
    split_mode: Optional[str] = None,
    category: Optional[str] = None,
    title: Optional[str] = None,
    source: Optional[str] = None,
    k: int = 5,
    use_hybrid: bool = True,
    use_reranking: bool = False,
    embedder: BaseEmbedder = Depends(get_embedder_dep),
    store: BaseVectorStore = Depends(get_vector_store_dep),
    reranker: BaseReranker = Depends(get_reranker_dep),
):
    logger.info("search_documents query=%s document_id=%s split_mode=%s category=%s title=%s source=%s k=%s use_hybrid=%s use_reranking=%s", query, document_id, split_mode, category, title, source, k, use_hybrid, use_reranking)
    """Hybrid or dense-only search without LLM generation. Returns matching chunks. Optional rerank."""
    fetch_k = 50 if use_reranking else k
    chunks = retrieve(
        query=query,
        k=fetch_k,
        document_id=document_id,
        split_mode=split_mode,
        category=category,
        title=title,
        source=source,
        embedder=embedder,
        store=store,
        use_hybrid=use_hybrid,
    )
    if use_reranking and chunks:
        chunks = rerank_results(query, chunks, top_k=k, reranker=reranker)
    return {"chunks": chunks}


@router.get("/", response_model=list[DocumentResponse])
def list_documents(skip: int = 0, limit: int = 20, db: Session = Depends(get_sync_db)):
    return get_documents(db, skip, limit)


@router.get("/{doc_id}", response_model=DocumentResponse)
def read_document(doc_id: int, db: Session = Depends(get_sync_db)):
    return get_document_by_id(doc_id, db)


@router.delete("/{doc_id}")
def remove_document(
    doc_id: int,
    db: Session = Depends(get_sync_db),
    store: BaseVectorStore = Depends(get_vector_store_dep),
):
    return delete_document(doc_id, db, store=store)
