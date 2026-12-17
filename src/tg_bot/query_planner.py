"""Bounded decomposition of compound questions; never a source of answer facts."""

import re
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

_CONJOINED_QUESTION = re.compile(
    r"\b(?:и|а|а\s+также|and|also)\s+"
    r"(?:насколько|сколько|каков\w*|како\w*|почему|как|где|когда|чем|how|what|why|where|when)\b",
    re.IGNORECASE,
)


class QueryPlan(BaseModel):
    """Search-only queries, not answers or an executable plan."""

    model_config = ConfigDict(frozen=True)
    queries: list[
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    ] = Field(min_length=2, max_length=6)


def is_compound_question(text: str) -> bool:
    """Cheap signal: do not spend a planning call on ordinary single questions."""
    return len(re.findall(r"\?+", text)) > 1 or bool(_CONJOINED_QUESTION.search(text))
