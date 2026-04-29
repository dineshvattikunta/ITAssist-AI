"""
RAG Vector Store
----------------
Manages FAISS-based vector store for internal IT log retrieval.
Uses sentence-transformers for local embedding (no API key needed).
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent.parent.parent / "db"
LOGS_FILE = DB_PATH / "logs.json"
FAISS_INDEX_FILE = DB_PATH / "vector_store" / "faiss.index"
FAISS_META_FILE = DB_PATH / "vector_store" / "meta.json"

_index = None          # FAISS index (lazy-loaded)
_meta: List[Dict] = [] # parallel list of metadata for each vector
_embed_model = None    # sentence-transformers model


# --------------------------------------------------------------------------- #
# Helpers                                                                      #
# --------------------------------------------------------------------------- #

def _get_embed_model():
    global _embed_model
    if _embed_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded SentenceTransformer model.")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed; using dummy embeddings."
            )
            _embed_model = "dummy"
    return _embed_model


def _embed(text: str) -> np.ndarray:
    model = _get_embed_model()
    if model == "dummy":
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        return rng.random(384).astype("float32")
    vec = model.encode([text], normalize_embeddings=True)[0]
    return vec.astype("float32")


def _build_or_load_index(documents: List[Dict]) -> None:
    """Build a fresh FAISS index from documents."""
    global _index, _meta
    try:
        import faiss  # type: ignore
    except ImportError:
        logger.error("faiss-cpu not installed. RAG disabled.")
        return

    dim = 384
    _index = faiss.IndexFlatIP(dim)   # inner-product (cosine on normalised vecs)
    _meta = []

    vectors = []
    for doc in documents:
        text = f"{doc.get('title', '')} {doc.get('description', '')} {doc.get('solution', '')}"
        vec = _embed(text)
        vectors.append(vec)
        _meta.append(doc)

    if vectors:
        matrix = np.stack(vectors)
        _index.add(matrix)

    logger.info("FAISS index built with %d documents.", len(_meta))


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #

async def init_vector_store() -> None:
    """Called at startup – load logs and build the FAISS index."""
    DB_PATH.mkdir(parents=True, exist_ok=True)
    (DB_PATH / "vector_store").mkdir(parents=True, exist_ok=True)

    # Seed sample logs if the file does not exist
    if not LOGS_FILE.exists():
        _seed_logs()

    with open(LOGS_FILE) as f:
        documents = json.load(f)

    _build_or_load_index(documents)


def retrieve(query: str, top_k: int = 5) -> Dict[str, Any]:
    """
    Retrieve the top-k most relevant log entries for *query*.

    Returns:
        {results: [...], score: float, latency_ms: float}
    """
    start = time.perf_counter()

    if _index is None or _index.ntotal == 0:
        return {"results": [], "score": 0.0, "latency_ms": 0.0}

    vec = _embed(query).reshape(1, -1)
    scores, indices = _index.search(vec, min(top_k, _index.ntotal))

    results = []
    best_score = 0.0
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        entry = dict(_meta[idx])
        entry["_score"] = float(score)
        results.append(entry)
        best_score = max(best_score, float(score))

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {"results": results, "score": best_score, "latency_ms": latency_ms}


def add_document(doc: Dict) -> None:
    """Add a single document to the live index (without rebuilding)."""
    global _index, _meta
    if _index is None:
        return

    text = f"{doc.get('title', '')} {doc.get('description', '')} {doc.get('solution', '')}"
    vec = _embed(text).reshape(1, -1)
    _index.add(vec)
    _meta.append(doc)

    # Persist metadata
    with open(FAISS_META_FILE, "w") as f:
        json.dump(_meta, f, indent=2)


def get_all_logs() -> List[Dict]:
    """Return all raw log documents."""
    if not LOGS_FILE.exists():
        return []
    with open(LOGS_FILE) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Seed data                                                                    #
# --------------------------------------------------------------------------- #

def _seed_logs() -> None:
    logs = [
        {
            "id": "log-001",
            "title": "VPN connection timeout",
            "description": "Users unable to connect to corporate VPN; connection times out after 30 seconds.",
            "solution": "1. Restart the VPN client. 2. Check firewall rules for UDP 1194. 3. Flush DNS with ipconfig /flushdns. 4. Reinstall VPN client if persistent.",
            "tags": ["vpn", "network", "timeout"],
            "severity": "high",
        },
        {
            "id": "log-002",
            "title": "Outlook not syncing emails",
            "description": "Outlook shows 'Disconnected' in the status bar; new emails not arriving.",
            "solution": "1. Check internet connectivity. 2. Go to File > Account Settings > Repair. 3. Clear Outlook cache (%localappdata%/Microsoft/Outlook). 4. Re-add the Exchange account.",
            "tags": ["outlook", "email", "sync"],
            "severity": "medium",
        },
        {
            "id": "log-003",
            "title": "Blue screen of death (BSOD) on Windows 10",
            "description": "Random BSOD with error IRQL_NOT_LESS_OR_EQUAL.",
            "solution": "1. Boot into Safe Mode. 2. Run sfc /scannow. 3. Update or roll back recently changed drivers. 4. Check RAM with Windows Memory Diagnostic. 5. Review Event Viewer for critical errors.",
            "tags": ["bsod", "windows", "driver", "crash"],
            "severity": "critical",
        },
        {
            "id": "log-004",
            "title": "Slow network file share access",
            "description": "Users report very slow access to network shared drives; copy speeds below 1 MB/s.",
            "solution": "1. Check switch port utilization on the file server port. 2. Disable SMB1 if enabled. 3. Enable Jumbo Frames on NICs. 4. Verify DNS is not resolving via slow path. 5. Defragment file server volumes.",
            "tags": ["network", "smb", "file-share", "performance"],
            "severity": "medium",
        },
        {
            "id": "log-005",
            "title": "Printer offline – cannot print",
            "description": "Printer shows offline in Windows although it is powered on and network-connected.",
            "solution": "1. Right-click printer > See what's printing > Printer menu > uncheck Use Printer Offline. 2. Restart Print Spooler service. 3. Delete stuck jobs in the spool folder. 4. Reinstall printer driver.",
            "tags": ["printer", "offline", "spooler"],
            "severity": "low",
        },
        {
            "id": "log-006",
            "title": "Active Directory account locked out repeatedly",
            "description": "User account gets locked out multiple times per day despite correct password.",
            "solution": "1. Use Microsoft LockoutStatus.exe to identify the locking DC. 2. Check Event ID 4625 on that DC. 3. Look for cached credentials on mapped drives, scheduled tasks, or mobile devices. 4. Clear all cached credentials via Credential Manager.",
            "tags": ["active-directory", "lockout", "security"],
            "severity": "high",
        },
        {
            "id": "log-007",
            "title": "SSL certificate error in browser",
            "description": "Users see ERR_CERT_AUTHORITY_INVALID or NET::ERR_CERT_DATE_INVALID on internal sites.",
            "solution": "1. Verify certificate expiry date. 2. Renew via internal CA if expired. 3. Ensure the root CA certificate is deployed via GPO to all machines. 4. Check system clock is synchronized via NTP.",
            "tags": ["ssl", "certificate", "browser", "pki"],
            "severity": "high",
        },
        {
            "id": "log-008",
            "title": "Application crashes on launch – missing DLL",
            "description": "Application fails with 'VCRUNTIME140.dll not found' or similar error.",
            "solution": "1. Install the appropriate Visual C++ Redistributable from Microsoft. 2. Run SFC /scannow to repair corrupted system files. 3. Re-install the application. 4. Deploy the correct DLL version via SCCM/Intune if enterprise-wide.",
            "tags": ["application", "dll", "crash", "runtime"],
            "severity": "medium",
        },
        {
            "id": "log-009",
            "title": "High CPU usage by Windows Search (SearchIndexer.exe)",
            "description": "SearchIndexer.exe consumes 90%+ CPU intermittently causing system sluggishness.",
            "solution": "1. Wait for indexing to complete (first run). 2. Reduce indexed locations in Control Panel > Indexing Options. 3. Rebuild the index. 4. Disable Search service if not needed. 5. Check for Windows Update KB issues.",
            "tags": ["performance", "cpu", "search", "windows"],
            "severity": "medium",
        },
        {
            "id": "log-010",
            "title": "Two-factor authentication app not generating codes",
            "description": "TOTP codes from Google Authenticator / Microsoft Authenticator are invalid.",
            "solution": "1. Sync device time via Settings > Date & Time > Sync Now. 2. If using Google Authenticator, use Time Correction for Codes in settings. 3. Re-enroll MFA if time sync does not resolve. 4. Escalate to Identity team for account unlock.",
            "tags": ["mfa", "totp", "authentication", "2fa"],
            "severity": "high",
        },
    ]
    LOGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOGS_FILE, "w") as f:
        json.dump(logs, f, indent=2)
    logger.info("Seeded %d sample log entries.", len(logs))
