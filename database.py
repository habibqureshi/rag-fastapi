# database.py
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncGenerator, Generator
from urllib.parse import quote_plus

from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker, declarative_base, Session

from configs import DB_HOST, DB_PASS, DB_PORT, DB_USER, DB, USE_CLOUD_SQL, ECHO_DB_LOGS
from custom_logger import get_logger_no_request

logger = get_logger_no_request(__name__)

Base = declarative_base()

engine = None
async_session = None
sync_engine = None
sync_session_factory = None


def _build_urls() -> tuple[str, str]:
    """Returns (sync_url, async_url) for MySQL."""
    safe_pass = quote_plus(DB_PASS) if DB_PASS else ""
    sync_url = f"mysql+pymysql://{DB_USER}:{safe_pass}@{DB_HOST}:{DB_PORT}/{DB}"
    async_url = f"mysql+aiomysql://{DB_USER}:{safe_pass}@{DB_HOST}:{DB_PORT}/{DB}"
    return sync_url, async_url


def _create_tables(engine_to_use):
    """Creates all tables using the given sync engine"""
    Base.metadata.create_all(engine_to_use)
    logger.info("Tables created successfully ✅")


async def init_db():
    global engine, async_session, sync_engine, sync_session_factory

    if engine is not None:
        return  # already initialized, skip

    if str(USE_CLOUD_SQL).lower() == "true":
        logger.info("Initializing Cloud SQL...")
        # TODO: add Cloud SQL connector logic here
        raise NotImplementedError("Cloud SQL not yet implemented")

    else:
        logger.info("Initializing local database...")
        sync_url, async_url = _build_urls()

        sync_engine = create_engine(
            sync_url,
            pool_pre_ping=True,
            pool_recycle=3600,
            echo=(str(ECHO_DB_LOGS).lower() == "true"),
        )
        _create_tables(sync_engine)
        sync_session_factory = sessionmaker(
            bind=sync_engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
        )

        engine = create_async_engine(
            async_url,
            pool_size=10,
            max_overflow=2,
            pool_pre_ping=True,   # ← checks connection health before using it
            pool_recycle=3600,    # ← recycle connections every 1 hour
            echo=(str(ECHO_DB_LOGS).lower() == "true"),  # ← check string, log SQL (dev only)
        )

    async_session = sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    logger.info("Database initialized ✅")


async def close_db():
    """Call this on app shutdown"""
    global engine, async_session, sync_engine, sync_session_factory
    if engine is not None:
        await engine.dispose()
        engine = None
        async_session = None
    if sync_engine is not None:
        sync_engine.dispose()
        sync_engine = None
        sync_session_factory = None
    logger.info("Database connection closed ✅")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    if async_session is None:
        raise RuntimeError("Database not initialized. Call init_db() on startup.")

    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_sync_engine():
    """Return the sync SQLAlchemy engine (for pgvector_store etc.). Call after init_db()."""
    return sync_engine


def get_sync_db() -> Generator[Session, None, None]:
    """Sync session for routes that use .query() (auth, users). Use with Depends(get_sync_db)."""
    if sync_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() on startup.")
    session = sync_session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def get_sync_db_context():
    """Sync session as context manager for one-off use (e.g. middleware). Use with run_in_executor in async code."""
    if sync_session_factory is None:
        raise RuntimeError("Database not initialized. Call init_db() on startup.")
    session = sync_session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# manual calls (async)
@asynccontextmanager
async def get_db_context():
    if async_session is None:
        raise RuntimeError("Database not initialized. Call init_db() on startup.")

    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise