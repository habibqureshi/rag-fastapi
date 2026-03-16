from sqlalchemy.orm import Session
from fastapi import HTTPException, UploadFile
from langchain_core.documents import Document as LCDocument

from custom_logger import get_logger_no_request
from models.document_model import Document
from rag.config import get_embedder, get_vector_store
from rag.embeddings.base import BaseEmbedder
from rag.indexing.loader import load_upload_file, load_text_content
from rag.indexing.sparse import build_sparse_vector
from rag.indexing.splitter import split_documents
from rag.vectorstore.base import BaseVectorStore

logger = get_logger_no_request(__name__)
CONTENT_PREVIEW_LENGTH = 200
GENERIC_ERROR_MSG = "An error occurred while processing your request. Please try again."


def ingest_document(
    text: str,
    title: str | None,
    source: str | None,
    category: str | None,
    db: Session,
    embedder: BaseEmbedder | None = None,
    store: BaseVectorStore | None = None,
) -> Document:
    """Ingest raw text: save to Postgres, chunk, embed, store in vector DB."""
    logger.info("ingest_document start title=%s", (title or "Untitled")[:50])
    doc_record = None
    try:
        doc_record = Document(
            title=title or "Untitled",
            source=source,
            category=category,
            content=text,
            content_preview=text[:CONTENT_PREVIEW_LENGTH],
            status="processing",
        )
        db.add(doc_record)
        db.commit()
        db.refresh(doc_record)
        logger.info("ingest_document doc_id=%s created, indexing", doc_record.id)

        lc_doc = load_text_content(text, source=source or "api")
        _index_document(lc_doc, doc_record, db, embedder=embedder, store=store)

        logger.info("ingest_document done doc_id=%s chunks=%s", doc_record.id, doc_record.chunk_count)
        return doc_record
    except HTTPException:
        raise
    except Exception as e:
        if doc_record and doc_record.id:
            try:
                doc_record.status = "failed"
                db.commit()
            except Exception:
                pass
        logger.exception("ingest_document failed: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_MSG)


async def ingest_file(
    file: UploadFile,
    title: str | None,
    source: str | None,
    category: str | None,
    db: Session,
    embedder: BaseEmbedder | None = None,
    store: BaseVectorStore | None = None,
) -> Document:
    """Ingest an uploaded file: extract text, save to Postgres, chunk, embed, store."""
    logger.info("ingest_file start filename=%s", file.filename)
    doc_record = None
    try:
        lc_doc = await load_upload_file(file)
        text = lc_doc.page_content

        doc_record = Document(
            title=title or file.filename or "Untitled",
            source=source or file.filename,
            category=category,
            content=text,
            content_preview=text[:CONTENT_PREVIEW_LENGTH],
            status="processing",
        )
        db.add(doc_record)
        db.commit()
        db.refresh(doc_record)
        logger.info("ingest_file doc_id=%s created, indexing", doc_record.id)

        _index_document(lc_doc, doc_record, db, embedder=embedder, store=store)

        logger.info("ingest_file done doc_id=%s chunks=%s", doc_record.id, doc_record.chunk_count)
        return doc_record
    except HTTPException:
        raise
    except Exception as e:
        if doc_record and doc_record.id:
            try:
                doc_record.status = "failed"
                db.commit()
            except Exception:
                pass
        logger.exception("ingest_file failed: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_MSG)


def _index_document(
    lc_doc: LCDocument,
    doc_record: Document,
    db: Session,
    embedder: BaseEmbedder | None = None,
    store: BaseVectorStore | None = None,
):
    """Shared pipeline: attach metadata -> split -> embed -> store in vector DB."""
    metadata = {"document_id": doc_record.id, "source": doc_record.source or "api"}
    if doc_record.category:
        metadata["category"] = doc_record.category
    if doc_record.title:
        metadata["title"] = doc_record.title
    lc_doc.metadata.update(metadata)

    chunks = split_documents([lc_doc])
    logger.info("_index_document doc_id=%s split into %d chunks", doc_record.id, len(chunks))

    _embedder = embedder or get_embedder()
    chunk_texts = [c.page_content for c in chunks]
    vectors = _embedder.embed_documents(chunk_texts)

    sparse_vectors = [build_sparse_vector(text) for text in chunk_texts]
    logger.info("_index_document doc_id=%s computed %d sparse vectors", doc_record.id, len(sparse_vectors))

    metadatas = [c.metadata for c in chunks]
    _store = store or get_vector_store()
    _store.add(vectors=vectors, documents=chunk_texts, metadatas=metadatas, sparse_vectors=sparse_vectors)

    doc_record.chunk_count = len(chunks)
    doc_record.status = "completed"
    db.commit()
    db.refresh(doc_record)


def get_documents(db: Session, skip: int = 0, limit: int = 20) -> list[Document]:
    try:
        logger.info("get_documents skip=%s limit=%s", skip, limit)
        out = (
            db.query(Document)
            .order_by(Document.created_at.desc())
            .offset(skip)
            .limit(limit)
            .all()
        )
        logger.info("get_documents done count=%s", len(out))
        return out
    except Exception as e:
        logger.exception("get_documents failed: %s", e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_MSG)


def get_document_by_id(doc_id: int, db: Session) -> Document:
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        return doc
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("get_document_by_id doc_id=%s failed: %s", doc_id, e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_MSG)


def delete_document(doc_id: int, db: Session, store: BaseVectorStore | None = None) -> dict:
    logger.info("delete_document start doc_id=%s", doc_id)
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        _store = store or get_vector_store()
        _store.delete_by_document_id(doc_id)

        db.delete(doc)
        db.commit()
        logger.info("delete_document done doc_id=%s", doc_id)
        return {"message": f"Document {doc_id} deleted"}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("delete_document doc_id=%s failed: %s", doc_id, e)
        raise HTTPException(status_code=500, detail=GENERIC_ERROR_MSG)
