"""
IT Support AI Assistant - FastAPI Backend
Main application entry point with CORS, middleware, and route registration.
"""

import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from routes.query import router as query_router
from routes.feedback import router as feedback_router
from routes.memory import router as memory_router
from routes.logs import router as logs_router
from routes.health import router as health_router
from rag.store import init_vector_store
from memory.memento import init_memory_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Metrics store (in-memory for this demo; swap for Redis/Prometheus in prod)  #
# --------------------------------------------------------------------------- #
metrics: dict = {
    "requests_total": 0,
    "llm_calls": 0,
    "rag_hits": 0,
    "memory_hits": 0,
    "firecrawl_calls": 0,
    "latencies": [],           # rolling list of (endpoint, ms) tuples
    "llm_latencies": [],
    "retrieval_latencies": [],
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup / shutdown lifecycle manager."""
    logger.info("🚀 Initialising IT Support AI backend …")
    await init_vector_store()
    await init_memory_store()
    app.state.metrics = metrics
    logger.info("✅ Backend ready.")
    yield
    logger.info("🛑 Shutting down …")


app = FastAPI(
    title="IT Support AI Assistant",
    description="RAG + Memory + LLM powered IT troubleshooting API",
    version="1.0.0",
    lifespan=lifespan,
)

# --------------------------------------------------------------------------- #
# CORS                                                                         #
# --------------------------------------------------------------------------- #
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Middleware – request timing + global metric counting                         #
# --------------------------------------------------------------------------- #
@app.middleware("http")
async def track_request(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

    m = request.app.state.metrics
    m["requests_total"] += 1
    m["latencies"].append({"path": request.url.path, "ms": elapsed_ms})
    if len(m["latencies"]) > 500:          # keep only last 500
        m["latencies"] = m["latencies"][-500:]

    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    return response


# --------------------------------------------------------------------------- #
# Global exception handler                                                     #
# --------------------------------------------------------------------------- #
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# --------------------------------------------------------------------------- #
# Routers                                                                      #
# --------------------------------------------------------------------------- #
app.include_router(query_router,    prefix="/query",    tags=["Query"])
app.include_router(feedback_router, prefix="/feedback", tags=["Feedback"])
app.include_router(memory_router,   prefix="/memory",   tags=["Memory"])
app.include_router(logs_router,     prefix="/logs",     tags=["Logs"])
app.include_router(health_router,   prefix="/health",   tags=["Health"])


@app.get("/metrics", tags=["Monitoring"])
async def get_metrics(request: Request):
    """Return collected runtime metrics for the monitoring dashboard."""
    m = request.app.state.metrics
    recent = m["latencies"][-100:]
    avg_latency = (
        round(sum(r["ms"] for r in recent) / len(recent), 2) if recent else 0
    )
    llm_recent = m["llm_latencies"][-50:]
    avg_llm = (
        round(sum(llm_recent) / len(llm_recent), 2) if llm_recent else 0
    )
    ret_recent = m["retrieval_latencies"][-50:]
    avg_ret = (
        round(sum(ret_recent) / len(ret_recent), 2) if ret_recent else 0
    )
    return {
        "requests_total": m["requests_total"],
        "llm_calls": m["llm_calls"],
        "rag_hits": m["rag_hits"],
        "memory_hits": m["memory_hits"],
        "firecrawl_calls": m["firecrawl_calls"],
        "avg_latency_ms": avg_latency,
        "avg_llm_latency_ms": avg_llm,
        "avg_retrieval_latency_ms": avg_ret,
        "recent_requests": recent[-20:],
    }
