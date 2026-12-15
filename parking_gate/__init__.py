"""Parking-gate logic: read a plate, then record the car's entry or exit in a store.

The store is a database when DATABASE_URL is set (any SQLAlchemy URL), and in memory otherwise.
"""
from .gate import GateEvent, ParkingGate
from .plates import normalize_plate
from .store import MemoryStore, PlateStore, SqlStore, Visit, open_store

__all__ = [
    "GateEvent", "ParkingGate", "normalize_plate",
    "MemoryStore", "PlateStore", "SqlStore", "Visit", "open_store",
]
