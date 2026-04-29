"""
Memento Memory System
---------------------
Persists successful IT fixes as structured JSON with embedding-based retrieval.
Memory entries are ranked by success_count for prioritised recall.
"""

import json
import logging
import time
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

MEMORY_FILE = Path(__file__).parent.parent.parent / "db" / "memory.json"

_memories: List[Dict] = []
_embed_model = None
_vectors: Optional[np.ndarray] = None  # shape (N, dim)


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            _embed_model = "dummy"
    return _embed_model


def _embed(text: str) -> np.ndarray:
    model = _get_embed_model()
    if model == "dummy":
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.random(384).astype("float32")
    vec = model.encode([text], normalize_embeddings=True)[0]
    return vec.astype("float32")


def _rebuild_vectors() -> None:
    global _vectors
    if not _memories:
        _vectors = None
        return
    vecs = []
    for m in _memories:
        emb = m.get("embedding")
        if emb:
            vecs.append(np.array(emb, dtype="float32"))
        else:
            vecs.append(_embed(m["issue"] + " " + m["solution"]))
    _vectors = np.stack(vecs)


def _save() -> None:
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Strip numpy arrays before serialising
    serialisable = []
    for m in _memories:
        entry = dict(m)
        emb = entry.get("embedding")
        if emb is not None and isinstance(emb, np.ndarray):
            entry["embedding"] = emb.tolist()
        serialisable.append(entry)
    with open(MEMORY_FILE, "w") as f:
        json.dump(serialisable, f, indent=2)


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #

async def init_memory_store() -> None:
    """Load persisted memory from disk at startup."""
    global _memories
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE) as f:
            _memories = json.load(f)
        logger.info("Loaded %d memory entries.", len(_memories))
    else:
        _memories = []
        _seed_memory()
    _rebuild_vectors()


def retrieve_memory(query: str, top_k: int = 3, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Return top-k memory entries relevant to *query*.

    Entries are ranked by combined score: cosine_similarity * log(1 + success_count).
    """
    start = time.perf_counter()

    if not _memories or _vectors is None:
        return {"results": [], "score": 0.0, "latency_ms": 0.0}

    q_vec = _embed(query)
    # Cosine similarities (vectors are normalised)
    sims = (_vectors @ q_vec).astype(float)

    # Boost by success count
    counts = np.array(
        [float(m.get("success_count", 1)) for m in _memories], dtype=float
    )
    boost = np.log1p(counts)
    combined = sims * boost

    top_indices = np.argsort(combined)[::-1][:top_k]

    results = []
    best_score = 0.0
    for idx in top_indices:
        score = float(combined[idx])
        if float(sims[idx]) < threshold:
            continue
        entry = {k: v for k, v in _memories[idx].items() if k != "embedding"}
        entry["_score"] = round(score, 4)
        entry["_similarity"] = round(float(sims[idx]), 4)
        results.append(entry)
        best_score = max(best_score, score)

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {"results": results, "score": best_score, "latency_ms": latency_ms}


def add_memory(issue: str, solution: str) -> Dict:
    """
    Add a new memory entry (called on positive feedback).
    If an entry with sufficient similarity already exists, increment its counter.
    """
    # Check for near-duplicate (sim > 0.90)
    if _vectors is not None and len(_memories) > 0:
        q_vec = _embed(issue)
        sims = (_vectors @ q_vec).astype(float)
        best_idx = int(np.argmax(sims))
        if sims[best_idx] > 0.90:
            _memories[best_idx]["success_count"] += 1
            _memories[best_idx]["solution"] = solution   # update with latest
            _rebuild_vectors()
            _save()
            logger.info("Updated memory entry %s.", _memories[best_idx]["id"])
            return _memories[best_idx]

    emb = _embed(issue + " " + solution)
    entry = {
        "id": str(uuid.uuid4()),
        "issue": issue,
        "solution": solution,
        "success_count": 1,
        "embedding": emb.tolist(),
    }
    _memories.append(entry)
    _rebuild_vectors()
    _save()
    logger.info("Added new memory entry %s.", entry["id"])
    return entry


def get_all_memory() -> List[Dict]:
    """Return all memory entries (without embeddings) sorted by success_count."""
    return sorted(
        [{k: v for k, v in m.items() if k != "embedding"} for m in _memories],
        key=lambda x: x.get("success_count", 0),
        reverse=True,
    )


def update_memory_entry(entry_id: str, updates: Dict) -> Optional[Dict]:
    """Patch an existing memory entry by ID."""
    for m in _memories:
        if m["id"] == entry_id:
            m.update(updates)
            _rebuild_vectors()
            _save()
            return {k: v for k, v in m.items() if k != "embedding"}
    return None


def delete_memory_entry(entry_id: str) -> bool:
    global _memories
    before = len(_memories)
    _memories = [m for m in _memories if m["id"] != entry_id]
    if len(_memories) < before:
        _rebuild_vectors()
        _save()
        return True
    return False


# --------------------------------------------------------------------------- #
# Seed data                                                                    #
# --------------------------------------------------------------------------- #

def _seed_memory() -> None:
    seeds = [
        {
            "issue": "Cannot connect to VPN",
            "solution": "Restart VPN client, flush DNS, check UDP 1194 firewall rule.",
            "success_count": 12,
        },
        {
            "issue": "Outlook disconnected not syncing",
            "solution": "Repair account in File > Account Settings, clear OST cache.",
            "success_count": 8,
        },
        {
            "issue": "Printer offline despite being powered on",
            "solution": "Uncheck 'Use Printer Offline', restart Print Spooler, delete stuck jobs.",
            "success_count": 15,
        },
    ]
    for s in seeds:
        add_memory(s["issue"], s["solution"])
        # Override success_count after insertion
        for m in _memories:
            if m["issue"] == s["issue"]:
                m["success_count"] = s["success_count"]
    _save()
    logger.info("Seeded %d memory entries.", len(seeds))
