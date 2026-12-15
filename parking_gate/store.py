"""Where visits are recorded.

PlateStore is the interface the gate uses. Two implementations:
  MemoryStore  default; nothing is saved when the process ends
  SqlStore     any database SQLAlchemy supports, chosen by a URL, e.g.
                 sqlite:///parking.db
                 postgresql+psycopg://user:pass@host:5432/parking
                 mysql+pymysql://user:pass@host:3306/parking
"""
import os
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import List, Optional, Protocol


@dataclass(frozen=True)
class Visit:
    id: int
    plate: str
    entered_at: datetime
    entry_confidence: Optional[float] = None
    entry_camera: Optional[str] = None
    exited_at: Optional[datetime] = None
    exit_confidence: Optional[float] = None
    exit_camera: Optional[str] = None

    @property
    def is_open(self) -> bool:
        return self.exited_at is None


class PlateStore(Protocol):
    def latest_visit(self, plate: str) -> Optional[Visit]: ...
    def open_visit(self, plate: str, at: datetime, confidence=None, camera=None) -> Visit: ...
    def close_visit(self, visit_id: int, at: datetime, confidence=None, camera=None) -> Visit: ...
    def parked(self) -> List[Visit]: ...
    def close(self) -> None: ...


class MemoryStore:
    def __init__(self):
        self._visits = {}
        self._next_id = 1

    def latest_visit(self, plate):
        mine = [v for v in self._visits.values() if v.plate == plate]
        return max(mine, key=lambda v: v.id, default=None)

    def open_visit(self, plate, at, confidence=None, camera=None):
        visit = Visit(self._next_id, plate, at, confidence, camera)
        self._visits[visit.id] = visit
        self._next_id += 1
        return visit

    def close_visit(self, visit_id, at, confidence=None, camera=None):
        visit = replace(self._visits[visit_id], exited_at=at, exit_confidence=confidence, exit_camera=camera)
        self._visits[visit_id] = visit
        return visit

    def parked(self):
        return sorted((v for v in self._visits.values() if v.is_open), key=lambda v: v.entered_at)

    def close(self):
        pass


class SqlStore:
    """Stores visits in one table, `visits` (see schema.sql). Creates it if it is missing."""

    def __init__(self, url: str, create_tables: bool = True):
        import sqlalchemy as sa

        self._sa = sa
        self.engine = sa.create_engine(url, future=True)
        meta = sa.MetaData()
        self.visits = sa.Table(
            "visits", meta,
            sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
            sa.Column("plate", sa.String(16), nullable=False, index=True),
            sa.Column("entered_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("entry_confidence", sa.Float),
            sa.Column("entry_camera", sa.String(64)),
            sa.Column("exited_at", sa.DateTime(timezone=True)),
            sa.Column("exit_confidence", sa.Float),
            sa.Column("exit_camera", sa.String(64)),
        )
        if create_tables:
            meta.create_all(self.engine)

    @staticmethod
    def _utc(dt):
        # SQLite gives back naive datetimes; everything is stored in UTC.
        return dt.replace(tzinfo=timezone.utc) if dt is not None and dt.tzinfo is None else dt

    def _visit(self, row):
        m = row._mapping
        return Visit(m["id"], m["plate"], self._utc(m["entered_at"]), m["entry_confidence"], m["entry_camera"],
                     self._utc(m["exited_at"]), m["exit_confidence"], m["exit_camera"])

    def _get(self, conn, visit_id):
        return self._visit(conn.execute(self.visits.select().where(self.visits.c.id == visit_id)).one())

    def latest_visit(self, plate):
        t = self.visits
        with self.engine.connect() as conn:
            row = conn.execute(t.select().where(t.c.plate == plate).order_by(t.c.id.desc()).limit(1)).first()
        return self._visit(row) if row else None

    def open_visit(self, plate, at, confidence=None, camera=None):
        with self.engine.begin() as conn:
            result = conn.execute(self.visits.insert().values(
                plate=plate, entered_at=at, entry_confidence=confidence, entry_camera=camera))
            return self._get(conn, result.inserted_primary_key[0])

    def close_visit(self, visit_id, at, confidence=None, camera=None):
        t = self.visits
        with self.engine.begin() as conn:
            conn.execute(t.update().where(t.c.id == visit_id).values(
                exited_at=at, exit_confidence=confidence, exit_camera=camera))
            return self._get(conn, visit_id)

    def parked(self):
        t = self.visits
        with self.engine.connect() as conn:
            rows = conn.execute(t.select().where(t.c.exited_at.is_(None)).order_by(t.c.entered_at)).all()
        return [self._visit(r) for r in rows]

    def close(self):
        self.engine.dispose()


def open_store(url: Optional[str] = None) -> PlateStore:
    """A SqlStore for `url` (or the DATABASE_URL environment variable), else a MemoryStore."""
    url = url or os.environ.get("DATABASE_URL")
    return SqlStore(url) if url else MemoryStore()


def utcnow():
    return datetime.now(timezone.utc)
