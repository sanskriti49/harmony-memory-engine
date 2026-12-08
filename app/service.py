"""Composition root shared by the API, CLI demo and evaluation (one implementation)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from app.config import Settings, settings as default_settings
from app.graph.assistant import Assistant, sqlite_checkpointer
from app.llm.factory import build_llm
from app.memory.embeddings import build_embedder
from app.memory.engine import MemoryEngine
from app.storage.sqlite_repo import SQLiteMemoryRepository


@dataclass
class Services:
    cfg: Settings
    repo: SQLiteMemoryRepository
    engine: MemoryEngine
    assistant: Assistant
    llm: object


def build_services(cfg: Optional[Settings] = None, *, llm=None, embedder=None,
                   in_memory_checkpoints: bool = False) -> Services:
    cfg = cfg or default_settings
    repo = SQLiteMemoryRepository(cfg.sqlite_path)
    llm = llm if llm is not None else build_llm(cfg)
    embedder = embedder or build_embedder(cfg.embedding_model)
    engine = MemoryEngine(repo, llm, embedder, extraction_mode=cfg.extraction_mode,
                          extraction_model=cfg.llm_extraction_model or None)
    if in_memory_checkpoints:
        checkpointer = None
    else:
        Path(cfg.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
        checkpointer = sqlite_checkpointer(cfg.checkpoint_db_path)
    assistant = Assistant(engine, llm, checkpointer=checkpointer)
    return Services(cfg, repo, engine, assistant, llm)
