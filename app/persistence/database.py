"""!
@file database.py
@brief SQLAlchemy engine/session management.
@author nitya
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.persistence.orm import Base


class Database:
    """!
    @brief Owns the engine and hands out transactional sessions.
    """

    def __init__(self, url: str) -> None:
        """!
        @brief Create the engine.
        @details For SQLite the connection may be shared across threads, in-memory databases use a
        StaticPool (one shared connection, otherwise each connection would see an empty database),
        and foreign keys plus WAL journaling are switched on for every connection.
        @param url SQLAlchemy database URL, e.g. "sqlite:///data/app.db".
        """
        kwargs: dict = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            if ":memory:" in url or url == "sqlite://":
                kwargs["poolclass"] = StaticPool
        self.engine: Engine = create_engine(url, future=True, **kwargs)
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _enable_sqlite_pragmas)
        self._session_factory = sessionmaker(bind=self.engine, expire_on_commit=False, future=True)

    def create_schema(self) -> None:
        """! @brief Create all tables that do not exist yet."""
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """!
        @brief Open a session that commits on success and rolls back on any error.
        @details Objects stay usable after commit (expire_on_commit=False).
        @return A context manager yielding the session.
        """
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def _enable_sqlite_pragmas(dbapi_connection, _record) -> None:  # pragma: no cover - driver hook
    """!
    @brief SQLAlchemy "connect" hook: enable foreign keys and WAL mode on a new SQLite connection.
    @param dbapi_connection The raw sqlite3 connection.
    @param _record Connection pool record (unused).
    """
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.close()
