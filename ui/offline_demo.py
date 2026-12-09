"""Standalone offline demo backend for Streamlit (scripted, zero network/keys)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.llm.base import LLMUsage
from app.main import app
from app.memory.embeddings import HashingEmbedder
from app.service import Services, build_services


class OfflineDemoLLM:
    """Deterministic scripted responder used ONLY for the Streamlit offline demo."""

    name = "mock"

    def __init__(self) -> None:
        self.usage = LLMUsage()

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        purpose: str,
        json_mode: bool = False,
        max_tokens: int = 800,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> str:
        self.usage.record(purpose, 0, 0, 0.0)
        if purpose == "extraction":
            return json.dumps({"memories": self._extract_scripted(messages[-1]["content"])})
        if purpose == "reconcile":
            return json.dumps({"decision": "update", "merged_value": self._reconcile_scripted(messages[-1]["content"]), "qualifier": ""})
        if purpose == "forget_resolve":
            return json.dumps({"scope": "ambiguous", "targets": []})
        return self._reply_scripted(messages)

    @staticmethod
    def _existing_aliases(prompt: str) -> list[tuple[str, str, str]]:
        out = []
        for line in prompt.splitlines():
            m = re.match(r"^(E\d+)\s+\[([^\]]+)\]\s+(.+)$", line.strip())
            if m:
                out.append((m.group(1), m.group(2), m.group(3)))
        return out

    @staticmethod
    def _new_user_text(prompt: str) -> str:
        marker = "NEW USER MESSAGE(S):\n"
        if marker in prompt:
            raw = prompt.split(marker, 1)[1].strip()
            try:
                items = json.loads(raw)
                if isinstance(items, list):
                    return " ".join(str(x) for x in items)
            except ValueError:
                return raw
        return prompt

    def _extract_scripted(self, prompt: str) -> list[dict[str, Any]]:
        text = self._new_user_text(prompt)
        low = text.lower()
        existing = self._existing_aliases(prompt)
        proposals: list[dict[str, Any]] = []

        def find_alias(prefix: str) -> str | None:
            for alias, key, _ in existing:
                if key.startswith(prefix):
                    return alias
            return None

        if any(w in low for w in ("diabetes", "loan", "debt", "temple", "church", "son ", "daughter ", "password", "pin ")):
            return []

        m_city = re.search(r"\b(?:moved to|live in|living in|based in)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", text)
        if m_city:
            city = m_city.group(1)
            alias = find_alias("residence.city")
            proposals.append({
                "action": "update" if alias else "add",
                "target": alias,
                "key": "residence.city",
                "value": f"Lives in {city}",
                "kind": "fact",
                "durability": "persistent",
                "applies_when": "local recommendations, weather, travel",
                "sensitive": [],
                "evidence": m_city.group(0),
            })

        if "kilometre" in low or "kilometer" in low or re.search(r"\bkm\b", low):
            alias = find_alias("preference.units.distance")
            proposals.append({
                "action": "update" if alias else "add",
                "target": alias,
                "key": "preference.units.distance",
                "value": "Prefers kilometres for distances",
                "kind": "preference",
                "durability": "persistent",
                "applies_when": "running, travel, distances",
                "sensitive": [],
                "evidence": "kilometres" if "kilometre" in low else ("kilometers" if "kilometer" in low else "km"),
            })
        elif "miles" in low:
            alias = find_alias("preference.units.distance")
            proposals.append({
                "action": "update" if alias else "add",
                "target": alias,
                "key": "preference.units.distance",
                "value": "Prefers miles for distances",
                "kind": "preference",
                "durability": "persistent",
                "applies_when": "running, travel, distances",
                "sensitive": [],
                "evidence": "miles",
            })

        for diet in ("vegetarian", "vegan", "pescatarian"):
            if diet in low:
                alias = find_alias("preference.diet")
                proposals.append({
                    "action": "update" if alias else "add",
                    "target": alias,
                    "key": "preference.diet",
                    "value": f"Follows a {diet} diet",
                    "kind": "preference",
                    "durability": "persistent",
                    "applies_when": "food, recipes, meal plans",
                    "sensitive": [],
                    "evidence": diet,
                })
                break

        if "rust" in low:
            alias = find_alias("preference.programming_language")
            proposals.append({
                "action": "update" if alias else "add",
                "target": alias,
                "key": "preference.programming_language",
                "value": "Prefers Rust for programming",
                "kind": "preference",
                "durability": "persistent",
                "applies_when": "coding and software examples",
                "sensitive": [],
                "evidence": "Rust" if "Rust" in text else "rust",
            })

        if "bullet" in low:
            alias = find_alias("communication_preference.format")
            proposals.append({
                "action": "update" if alias else "add",
                "target": alias,
                "key": "communication_preference.format",
                "value": "Prefers bullet-point responses",
                "kind": "communication_preference",
                "durability": "persistent",
                "applies_when": "always",
                "sensitive": [],
                "evidence": "bullet" if "bullet" in low else text[:40],
            })

        return proposals

    @staticmethod
    def _reconcile_scripted(prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("NEW: "):
                return line[5:].strip()
        return "Updated value"

    @staticmethod
    def _reply_scripted(messages: list[dict[str, str]]) -> str:
        system = messages[0]["content"]
        user_msg = messages[-1]["content"].lower()
        notes = []
        if "<notes>" in system and "</notes>" in system:
            block = system.split("<notes>", 1)[1].split("</notes>", 1)[0].strip()
            notes = [ln.lstrip("- ").strip() for ln in block.splitlines() if ln.strip()]

        if "MEMORY UPDATE:" in system:
            update_note = system.split("MEMORY UPDATE:", 1)[1].splitlines()[0].strip()
            return f"[Offline Demo] {update_note}"

        if "run" in user_msg or "distance" in user_msg:
            if any("kilometre" in n.lower() for n in notes):
                return "[Offline Demo] Aim for an easy 6–8 km recovery run."
            if any("miles" in n.lower() for n in notes):
                return "[Offline Demo] Aim for an easy 3–5 miles recovery run."
            return "[Offline Demo] Aim for an easy 30-minute recovery run."

        if "dinner" in user_msg or "recipe" in user_msg or "eat" in user_msg:
            if any("vegetarian" in n.lower() for n in notes):
                return "[Offline Demo] How about palak paneer with jeera rice (vegetarian)?"
            if any("vegan" in n.lower() for n in notes):
                return "[Offline Demo] How about chickpea and spinach curry with rice (vegan)?"
            return "[Offline Demo] How about a quick stir-fry with rice?"

        if notes:
            return "[Offline Demo] Keeping your relevant notes in mind (" + "; ".join(notes) + "), here is a tailored answer."
        return "[Offline Demo] Got it! Ask me about running distances, dinner ideas, coding, or say 'What do you remember about me?'."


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
    svc = build_services(cfg, llm=OfflineDemoLLM(), embedder=HashingEmbedder())
    app.state.services = svc
    return TestClient(app), svc
