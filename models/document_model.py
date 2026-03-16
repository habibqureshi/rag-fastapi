from sqlalchemy import Column, Integer, String, Text, DateTime, func
from database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=True, index=True)
    source = Column(String(255), nullable=True)
    category = Column(String(100), nullable=True, index=True)
    url = Column(String(255), nullable=True)
    content = Column(Text, nullable=True)
    content_preview = Column(Text, nullable=True)
    status = Column(String(50), nullable=True, default="pending")
    chunk_count = Column(Integer, nullable=True, default=0)
    created_at = Column(DateTime, server_default=func.now())
    updated_at = Column(DateTime, server_default=func.now(), onupdate=func.now())
