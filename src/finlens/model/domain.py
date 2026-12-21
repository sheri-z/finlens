"""Plain data objects that travel between the services.

They carry data and hold no logic beyond small helpers. What comes in and goes out of the API
is in `schema.py`.
"""

from dataclasses import asdict, dataclass, field

# Weight of the LLM relevance score in the final page score (the rest is the vector score)
LLM_WEIGHT = 0.7


@dataclass
class RetrievedPage:
    """A report page found by retrieval, with the scores that ranked it."""

    sha1: str
    page: int
    text: str
    vector_score: float
    llm_score: float | None = None
    reasoning: str = ""
    chunk_ids: list[int] = field(default_factory=list)  # chunks of this page that were hit

    @property
    def score(self) -> float:
        if self.llm_score is None:
            return self.vector_score
        return LLM_WEIGHT * self.llm_score + (1 - LLM_WEIGHT) * self.vector_score


@dataclass
class Answer:
    """The result of answering one question, before it is shaped for the API."""

    question: str
    kind: str
    value: str | float | int | bool | list[str]
    references: list[dict] = field(default_factory=list)  # [{"sha1", "page"}]
    reasoning_summary: str = ""
    step_by_step_analysis: str = ""
    company: str | None = None
    retrieved_pages: list[int] = field(default_factory=list)
    dropped_pages: list[int] = field(default_factory=list)  # cited but not retrieved
    source: str = "knowledge_base"  # or "web"
    web_sources: list[dict] = field(default_factory=list)  # [{"title", "url"}] for web answers
    evidence: list[dict] = field(default_factory=list)  # pages and chunks behind the answer

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Company:
    """A report in the knowledge base, with the names a question may use for it."""

    sha1: str
    name: str  # organizer name, as used in the questions
    names: tuple[str, ...] = ()  # every name the router matches for this company
    currency: str | None = None  # currency of the report, as extracted by the tagging step


@dataclass(frozen=True)
class Comparison:
    """What a question that compares several companies asks for."""

    direction: str  # "lowest" or "highest"
    metric: str  # for example "total assets"
    currency: str  # for example "EUR"


@dataclass
class UpdateJob:
    """The state of the background update of the knowledge base (`POST /reload?parse=true`)."""

    state: str = "idle"  # idle, running, done or failed
    stage: str | None = None  # the stage that is running, or the last one that finished
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    companies: int | None = None  # companies in the knowledge base after a successful update
