from typing import Any

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field


class RetrievalDecision(BaseModel):
    retrieve_documents: bool = Field(
        description=(
            "True when answering requires an ingested corpus document, such as "
            "an HR policy, FAQ, handbook, or holiday calendar. Employee "
            "identities, leave balances, leave requests/statuses, and team-leave "
            "records are SQLite tool data, not corpus documents."
        )
    )
    requested_region: str | None = Field(
        default=None,
        description=(
            "The country/office region the user is specifically asking about, "
            "as its region code (for example Germany is DE), or null when the "
            "request is not region-specific."
        ),
    )


def create_retrieval_router(model_name: str) -> Any:
    model = init_chat_model(model_name, temperature=0)
    return model.with_structured_output(RetrievalDecision)
