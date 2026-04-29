"""
/memory endpoints
-----------------
CRUD operations over the Memento memory store.
"""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from memory.memento import get_all_memory, add_memory, update_memory_entry, delete_memory_entry

logger = logging.getLogger(__name__)
router = APIRouter()


class MemoryEntryCreate(BaseModel):
    issue: str = Field(..., min_length=3)
    solution: str = Field(..., min_length=3)


class MemoryEntryUpdate(BaseModel):
    issue: Optional[str] = None
    solution: Optional[str] = None
    success_count: Optional[int] = None


@router.get("")
async def list_memory():
    """Return all memory entries sorted by success frequency (descending)."""
    entries = get_all_memory()
    return {"count": len(entries), "entries": entries}


@router.post("")
async def create_memory(req: MemoryEntryCreate):
    """Manually add a fix to the memory store."""
    entry = add_memory(req.issue, req.solution)
    return {
        "message": "Memory entry created.",
        "entry": {k: v for k, v in entry.items() if k != "embedding"},
    }


@router.patch("/{entry_id}")
async def patch_memory(entry_id: str, updates: MemoryEntryUpdate):
    """Update fields of an existing memory entry."""
    patch_data = updates.model_dump(exclude_none=True)
    if not patch_data:
        raise HTTPException(status_code=400, detail="No fields to update.")
    result = update_memory_entry(entry_id, patch_data)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found.")
    return {"message": "Entry updated.", "entry": result}


@router.delete("/{entry_id}")
async def remove_memory(entry_id: str):
    """Delete a memory entry by ID."""
    ok = delete_memory_entry(entry_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Entry {entry_id} not found.")
    return {"message": f"Entry {entry_id} deleted."}
