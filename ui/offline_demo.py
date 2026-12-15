"""Standalone offline demo backend for Streamlit (scripted, zero network/keys)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.service import Services, build_services


def create_offline_demo_backend(db_dir: Path) -> tuple[TestClient, Services]:
    """Build an isolated in-process FastAPI TestClient in clearly labelled offline demo mode."""
    db_dir.mkdir(parents=True, exist_ok=True)
    cfg = Settings(
        database_url=f"sqlite:///{db_dir / 'streamlit_offline_demo.db'}",
        checkpoint_db_path=str(db_dir / "streamlit_offline_demo.ckpt"),
        llm_provider="mock",
        llm_model="",
        embedding_model="hashing",
        extraction_mode="sync",
    )
    svc = build_services(cfg)
    return TestClient(create_app(svc)), svc
