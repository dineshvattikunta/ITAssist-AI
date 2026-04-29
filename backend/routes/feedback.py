"""
/feedback endpoint
------------------
Accepts user feedback on a solution.  Successful fixes are stored in Memento.
"""

import logging

from fastapi import APIRouter
from pydantic import BaseModel, Field

from memory.memento import add_memory

logger = logging.getLogger(__name__)
router = APIRouter()


class FeedbackRequest(BaseModel):
    issue: str = Field(..., min_length=3)
    solution: str = Field(..., min_length=3)
    success: bool = Field(..., description="True if the solution resolved the issue")
    notes: str = Field("", description="Optional user notes")


class FeedbackResponse(BaseModel):
    stored: bool
    message: str
    memory_entry: dict = {}


@router.post("", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest):
    """
    Process user feedback:
    - success=True  → store/update in Memento memory
    - success=False → log for future model improvement (future: flag for review)
    """
    if req.success:
        solution_text = req.solution
        if req.notes:
            solution_text += f"\n\nUser notes: {req.notes}"

        entry = add_memory(req.issue, solution_text)
        logger.info("Positive feedback stored. Memory entry id=%s", entry.get("id"))

        return FeedbackResponse(
            stored=True,
            message="Solution stored in memory. Thank you for the feedback!",
            memory_entry={k: v for k, v in entry.items() if k != "embedding"},
        )
    else:
        logger.info(
            "Negative feedback received for issue: %.80s", req.issue
        )
        # Future: append to a review queue, trigger retraining, etc.
        return FeedbackResponse(
            stored=False,
            message="Feedback noted. We'll use this to improve future responses.",
        )
