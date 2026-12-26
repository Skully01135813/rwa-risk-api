"""Structured response contracts for conversational intelligence."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)


MAX_PROVIDER_ITERATIONS = 5
MAX_TOTAL_TOOL_CALLS = 8
MAX_QUESTION_LENGTH = 4000
MAX_ANSWER_LENGTH = 32000


class AssistantContractModel(BaseModel):
    """Strict base model for conversational intelligence."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class AssistantRequest(AssistantContractModel):
    """Natural language request with optional portfolio context."""

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH,
    )

    portfolio_reference: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
    )

    @model_validator(mode="after")
    def validate_request(self):

        if not self.question.strip():
            raise ValueError(
                "Question cannot be blank."
            )

        if (
            self.portfolio_reference is not None
            and not self.portfolio_reference.strip()
        ):
            raise ValueError(
                "Portfolio reference cannot be blank."
            )

        return self


class ExecutionStatistics(AssistantContractModel):
    """Bounded conversational execution statistics."""

    provider_iterations: int = Field(
        default=0,
        ge=0,
        le=MAX_PROVIDER_ITERATIONS,
    )

    tool_calls: int = Field(
        default=0,
        ge=0,
        le=MAX_TOTAL_TOOL_CALLS,
    )

    successful_tool_calls: int = Field(
        default=0,
        ge=0,
        le=MAX_TOTAL_TOOL_CALLS,
    )

    failed_tool_calls: int = Field(
        default=0,
        ge=0,
        le=MAX_TOTAL_TOOL_CALLS,
    )

    @model_validator(mode="after")
    def validate_statistics(self):

        if (
            self.successful_tool_calls
            + self.failed_tool_calls
            != self.tool_calls
        ):
            raise ValueError(
                "Tool execution counts are inconsistent."
            )

        if self.tool_calls and not self.provider_iterations:
            raise ValueError(
                "Tool execution requires a provider iteration."
            )

        return self


class AssistantError(AssistantContractModel):
    """Controlled conversational intelligence failure."""

    code: str = Field(
        min_length=1,
        max_length=128,
    )

    message: str = Field(
        min_length=1,
        max_length=2000,
    )

    retryable: bool = False

    @model_validator(mode="after")
    def validate_error(self):

        if not self.code.strip():
            raise ValueError(
                "Error code cannot be blank."
            )

        if not self.message.strip():
            raise ValueError(
                "Error message cannot be blank."
            )

        return self


class AssistantResponse(AssistantContractModel):
    """Structured result shared by voice and dashboard interfaces."""

    status: Literal[
        "SUCCESS",
        "CLARIFICATION_REQUIRED",
        "NO_FINANCIAL_DATA",
        "PROVIDER_ERROR",
        "TOOL_ERROR",
        "VALIDATION_ERROR",
        "LIMIT_EXCEEDED",
    ]

    answer: str = Field(
        min_length=1,
        max_length=MAX_ANSWER_LENGTH,
    )

    assessment_type: Literal[
        "PORTFOLIO",
        "PROPERTY",
    ] | None = None

    assessment: (
        PortfolioRiskResponse
        | PropertyRiskResponse
        | None
    ) = None

    clarification_required: bool = False

    human_review_required: bool = False

    error: AssistantError | None = None

    statistics: ExecutionStatistics = Field(
        default_factory=ExecutionStatistics,
    )

    @model_validator(mode="after")
    def validate_response(self):

        if not self.answer.strip():
            raise ValueError(
                "Assistant answer cannot be blank."
            )

        expected_clarification = (
            self.status == "CLARIFICATION_REQUIRED"
        )

        if self.clarification_required != expected_clarification:
            raise ValueError(
                "Clarification status is inconsistent."
            )

        if self.status == "SUCCESS":

            if self.assessment is None:
                raise ValueError(
                    "Successful responses require a financial assessment."
                )

            if self.error is not None:
                raise ValueError(
                    "Successful responses cannot contain errors."
                )

            if self.statistics.successful_tool_calls < 1:
                raise ValueError(
                    "Successful responses require financial tool retrieval."
                )

            if self.statistics.failed_tool_calls:
                raise ValueError(
                    "Successful responses cannot contain failed tool calls."
                )

            if isinstance(
                self.assessment,
                PortfolioRiskResponse,
            ):

                expected_type = "PORTFOLIO"

            elif isinstance(
                self.assessment,
                PropertyRiskResponse,
            ):

                expected_type = "PROPERTY"

            else:

                raise ValueError(
                    "Unsupported financial assessment."
                )

            if self.assessment_type != expected_type:
                raise ValueError(
                    "Financial assessment type is inconsistent."
                )

            if (
                self.assessment.human_review_required
                and not self.human_review_required
            ):
                raise ValueError(
                    "Financial human review requirements cannot be suppressed."
                )

        else:

            if (
                self.assessment is not None
                or self.assessment_type is not None
            ):
                raise ValueError(
                    "Unsuccessful responses cannot expose financial assessments."
                )

        failure_statuses = {
            "PROVIDER_ERROR",
            "TOOL_ERROR",
            "VALIDATION_ERROR",
            "LIMIT_EXCEEDED",
        }

        if self.status in failure_statuses:

            if self.error is None:
                raise ValueError(
                    "Failure responses require a controlled error."
                )

            if not self.human_review_required:
                raise ValueError(
                    "Failure responses require human review."
                )

        elif self.error is not None:

            raise ValueError(
                "Unexpected error in assistant response."
            )

        return self
