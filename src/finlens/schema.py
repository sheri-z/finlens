"""Every Pydantic class of the project, in one place.

Three groups:
    1. what the LLM must return (structured outputs; the field descriptions are part of the prompt,
       because the OpenAI SDK sends the schema with its descriptions to the model)
    2. what the API accepts (input)
    3. what the API returns (output)
Dataclasses that carry data inside the service are in `model/domain.py`.
"""

from typing import Literal

from pydantic import BaseModel, Field, create_model

# =============================================================================
# 1. LLM structured outputs
# =============================================================================
# Tagging: document metadata from the first pages of a report
Industry = Literal[
    "Technology", "Financial Services", "Healthcare", "Automotive",
    "Retail", "Energy and Utilities", "Hospitality", "Telecommunications",
    "Media & Entertainment", "Pharmaceuticals", "Aerospace & Defense",
    "Transport & Logistics", "Food & Beverage",
]  # fmt: skip


class EndOfPeriod(BaseModel):
    year: int
    month: int = Field(ge=1, le=12)


class DocumentMetadata(BaseModel):
    company_name: str = Field(description="Full legal name of the reporting company")
    aliases: list[str] = Field(
        description="Other names used for the company: short names, former names, "
        "stock tickers with and without exchange prefix (e.g. 'HCA', 'NYSE: HCA')"
    )
    currency: str = Field(description="ISO 4217 code of the main reporting currency, e.g. USD")
    major_industry: Industry
    end_of_period: EndOfPeriod = Field(description="End of the fiscal period the report covers")


# Reranking: how well a page answers the question
class BlockRanking(BaseModel):
    """Rank retrieved text block relevance to a query."""

    # Added to the original schema: without it, scores are matched to blocks by list
    # position, and the model sometimes returns them in a different order.
    block_number: int = Field(description="Number of the ranked block, N in 'Block N'")
    reasoning: str = Field(
        description="Analysis of the block, identifying key information and how it relates to the query"
    )
    relevance_score: float = Field(
        description="Relevance score from 0 to 1, where 0 is Completely Irrelevant and 1 is Perfectly Relevant"
    )


class BlockRankings(BaseModel):
    """Rank retrieved multiple text blocks relevance to a query."""

    block_rankings: list[BlockRanking] = Field(
        description="A list of text blocks and their associated relevance scores."
    )


# Answers, one schema per answer type
AnswerKind = Literal["name", "number", "boolean", "names"]


class NameAnswer(BaseModel):
    step_by_step_analysis: str = Field(
        description="Detailed step-by-step analysis of the answer with at least 5 steps and at least 150 words. Pay special attention to the wording of the question to avoid being tricked. Sometimes it seems that there is an answer in the context, but this is might be not the requested value, but only a similar one."
    )
    reasoning_summary: str = Field(
        description="Concise summary of the step-by-step reasoning process. Around 50 words."
    )
    relevant_pages: list[int] = Field(
        description="""
List of page numbers containing information directly used to answer the question. Include only:
- Pages with direct answers or explicit statements
- Pages with key information that strongly supports the answer
Do not include pages with only tangentially related information or weak connections to the answer.
At least one page should be included in the list.
"""
    )
    final_answer: str | Literal["N/A"] = Field(
        description="""
If it is a company name, should be extracted exactly as it appears in question.
If it is a person name, it should be their full name.
If it is a product name, it should be extracted exactly as it appears in the context.
Without any extra information, words or comments.
- Return 'N/A' if information is not available in the context
"""
    )


class NumberAnswer(BaseModel):
    step_by_step_analysis: str = Field(
        description="""
Detailed step-by-step analysis of the answer with at least 5 steps and at least 150 words.
**Strict Metric Matching Required:**    

1. Determine the precise concept the question's metric represents. What is it actually measuring?
2. Examine potential metrics in the context. Don't just compare names; consider what the context metric measures.
3. Accept ONLY if: The context metric's meaning *exactly* matches the target metric. Synonyms are acceptable; conceptual differences are NOT.
4. Reject (and use 'N/A') if:
    - The context metric covers more or less than the question's metric.
    - The context metric is a related concept but not the *exact* equivalent (e.g., a proxy or a broader category).
    - Answering requires calculation, derivation, or inference.
    - Aggregation Mismatch: The question needs a single value but the context offers only an aggregated total
5. No Guesswork: If any doubt exists about the metric's equivalence, default to `N/A`."
"""
    )
    reasoning_summary: str = Field(
        description="Concise summary of the step-by-step reasoning process. Around 50 words."
    )
    relevant_pages: list[int] = Field(
        description="""
List of page numbers containing information directly used to answer the question. Include only:
- Pages with direct answers or explicit statements
- Pages with key information that strongly supports the answer
Do not include pages with only tangentially related information or weak connections to the answer.
At least one page should be included in the list.
"""
    )
    final_answer: float | int | Literal["N/A"] = Field(
        description="""
An exact metric number is expected as the answer.
- Example for percentages:
    Value from context: 58,3%
    Final answer: 58.3

Pay special attention to any mentions in the context about whether metrics are reported in units, thousands, or millions to adjust number in final answer with no changes, three zeroes or six zeroes accordingly.
Pay attention if value wrapped in parentheses, it means that value is negative.

- Example for negative values:
    Value from context: (2,124,837) CHF
    Final answer: -2124837

- Example for numbers in thousands:
    Value from context: 4970,5 (in thousands $)
    Final answer: 4970500
- Example for numbers in millions:
    Value from context: 59,245 (in € million)
    Final answer: 59245000000
    The final answer is always the full number. Never return 59245 for a value stated in millions.

- Return 'N/A' if metric provided is in a different currency than mentioned in the question
    Example of value from context: 780000 USD, but question mentions EUR
    Final answer: 'N/A'

- Return 'N/A' if metric is not directly stated in context EVEN IF it could be calculated from other metrics in the context
    Example: Requested metric: Dividend per Share; Only available metrics from context: Total Dividends Paid ($5,000,000), and Number of Outstanding Shares (1,000,000); Calculated DPS = Total Dividends / Outstanding Shares.
    Final answer: 'N/A'

- Return 'N/A' if information is not available in the context
"""
    )


class BooleanAnswer(BaseModel):
    step_by_step_analysis: str = Field(
        description="Detailed step-by-step analysis of the answer with at least 5 steps and at least 150 words. Pay special attention to the wording of the question to avoid being tricked. Sometimes it seems that there is an answer in the context, but this is might be not the requested value, but only a similar one."
    )
    reasoning_summary: str = Field(
        description="Concise summary of the step-by-step reasoning process. Around 50 words."
    )
    relevant_pages: list[int] = Field(
        description="""
List of page numbers containing information directly used to answer the question. Include only:
- Pages with direct answers or explicit statements
- Pages with key information that strongly supports the answer
Do not include pages with only tangentially related information or weak connections to the answer.
At least one page should be included in the list.
"""
    )
    # Fixed a slip in the original description, which said to return False when the
    # information IS in the context.
    final_answer: bool = Field(
        description="""
A boolean value (True or False) extracted from the context that precisely answers the question.
If the question asks whether something happened and the context has no information about it, return False.
"""
    )


class NamesAnswer(BaseModel):
    step_by_step_analysis: str = Field(
        description="Detailed step-by-step analysis of the answer with at least 5 steps and at least 150 words. Pay special attention to the wording of the question to avoid being tricked. Sometimes it seems that there is an answer in the context, but this is might be not the requested entity, but only a similar one."
    )
    reasoning_summary: str = Field(
        description="Concise summary of the step-by-step reasoning process. Around 50 words."
    )
    relevant_pages: list[int] = Field(
        description="""
List of page numbers containing information directly used to answer the question. Include only:
- Pages with direct answers or explicit statements
- Pages with key information that strongly supports the answer
Do not include pages with only tangentially related information or weak connections to the answer.
At least one page should be included in the list.
"""
    )
    final_answer: list[str] | Literal["N/A"] = Field(
        description="""
Each entry should be extracted exactly as it appears in the context.

If the question asks about positions (e.g., changes in positions), return ONLY position titles, WITHOUT names or any additional information. Appointments on new leadership positions also should be counted as changes in positions. If several changes related to position with same title are mentioned, return title of such position only once. Position title always should be in singular form.
Example of answer ['Chief Technology Officer', 'Board Member', 'Chief Executive Officer']

If the question asks about names, return ONLY the full names exactly as they are in the context.
Example of answer ['Carly Kennedy', 'Brian Appelgate Jr.']

If the question asks about new launched products, return ONLY the product names exactly as they are in the context. Candidates for new products or products in testing phase not counted as new launched products.
Example of answer ['EcoSmart 2000', 'GreenTech Pro']

- Return 'N/A' if information is not available in the context
"""
    )


ANSWER_SCHEMAS: dict[str, type[BaseModel]] = {
    "name": NameAnswer,
    "number": NumberAnswer,
    "boolean": BooleanAnswer,
    "names": NamesAnswer,
}


def _web_schema(kind_schema: type[BaseModel]) -> type[BaseModel]:
    """Web answer schema for one answer type, reusing that type's final_answer field."""
    final = kind_schema.model_fields["final_answer"]
    return create_model(
        f"Web{kind_schema.__name__}",
        step_by_step_analysis=(
            str,
            Field(description="Step-by-step analysis of the search results, at least 3 steps."),
        ),
        reasoning_summary=(
            str,
            Field(description="Concise summary of the reasoning. Around 50 words."),
        ),
        used_results=(
            list[int],
            Field(
                description="Numbers of the search results the answer is based on. Empty if the answer is N/A."
            ),
        ),
        final_answer=(final.annotation, Field(description=final.description)),
    )


WEB_ANSWER_SCHEMAS: dict[str, type[BaseModel]] = {
    kind: _web_schema(schema) for kind, schema in ANSWER_SCHEMAS.items()
}


# Classification of a question that comes without an answer type
class QuestionKind(BaseModel):
    kind: Literal["number", "boolean", "name", "names"]


# Web search result (MCP server)
class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str


# =============================================================================
# 2. API input
# =============================================================================
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=[
        "What was the Dividend per share (in USD) for Ritchie Bros. Auctioneers Incorporated?"
    ])  # fmt: skip
    kind: Literal["number", "boolean", "name", "names"] | None = Field(
        default=None, description="Answer type. Detected automatically if omitted."
    )


# =============================================================================
# 3. API output
# =============================================================================
class PageReference(BaseModel):
    company: str
    page: int


class WebSource(BaseModel):
    title: str
    url: str


class Usage(BaseModel):
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None = Field(description="Estimated; null if a model has no price")
    tokens_by_stage: dict[str, dict[str, int]]
    latency_seconds: dict[str, float] = Field(description="Per stage, and total")


class AskResponse(BaseModel):
    request_id: str = Field(description="Also in the request log line")
    question: str
    kind: str
    kind_detected: bool
    answer: str | float | int | bool | list[str]
    source: Literal["knowledge_base", "web"]
    company: str | None
    references: list[PageReference] = Field(description="Report pages, for knowledge base answers")
    web_sources: list[WebSource] = Field(description="URLs, for web answers")
    reasoning_summary: str
    fallback_reason: str | None = Field(description="Why the web was used, if it was")
    trace: list[str] = Field(description="Workflow steps taken")
    usage: Usage
    seconds: float


class CompanyInfo(BaseModel):
    name: str
    sha1: str


class ReloadResponse(BaseModel):
    companies: int = Field(description="Companies in the knowledge base after the reload")


class UpdateStatus(BaseModel):
    state: Literal["idle", "running", "done", "failed"]
    stage: str | None = Field(description="Stage that is running, or the last one that finished")
    started_at: str | None
    finished_at: str | None
    error: str | None
    companies: int | None = Field(description="Companies in the knowledge base after the update")


class ReportAccepted(BaseModel):
    sha1: str = Field(description="SHA1 of the PDF, which identifies the report")
    update: UpdateStatus
