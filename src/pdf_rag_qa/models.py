from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    page_number: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    id: str
    source: str
    page_number: int
    text: str
    distance: float
