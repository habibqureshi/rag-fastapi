from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class DocumentCreate(BaseModel):
    content: str
    title: Optional[str] = None
    source: Optional[str] = None
    category: Optional[str] = None

class DocumentChunk(BaseModel):
    id: int
    document_id: int
    chunk_index: int
    content: str
    created_at: datetime
    updated_at: datetime

class DocumentResponse(BaseModel):
    id: int
    title: Optional[str] = None
    source: Optional[str] = None
    category: Optional[str] = None
    url: Optional[str] = None
    content_preview: Optional[str] = None
    chunk_count: Optional[int] = 0
    status: Optional[str] = None
    chunks: Optional[list[DocumentChunk]] = None
    created_at: datetime

    class Config:
        from_attributes = True




class QueryRequest(BaseModel):
    document_id: Optional[int] = None
    split_mode: Optional[str] = None
    query: str
    category: Optional[str] = None
    title: Optional[str] = None
    source: Optional[str] = None
    k: int = 5
    use_hybrid: bool = True
    use_reranking: bool = True
    use_query_expansion: bool = False
    n_expansions: int = 3


class SourceChunk(BaseModel):
    text: str
    metadata: dict
    score: float


class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


class SearchResponse(BaseModel):
    chunks: list[SourceChunk]
