"""Controlled orchestration of conversational financial intelligence."""

import json

from copy import deepcopy

from pydantic import ValidationError

from ai_intelligence.provider import (
    AIProvider,
    ConversationMessage,
    ProviderResponse,
    ProviderError,
)

from ai_intelligence.models import (
    AssistantRequest,
    AssistantResponse,
    AssistantError,
    ExecutionStatistics,
    MAX_PROVIDER_ITERATIONS,
    MAX_TOTAL_TOOL_CALLS,
    MAX_ANSWER_LENGTH,
)

from ai_intelligence.asset_service import (
    get_portfolio_assessment,
    get_property_assessment,
)

from ai_intelligence.tool_executor import execute_tool

from ai_intelligence.response_builder import (
    build_financial_answer,
)

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)


SYSTEM_PROMPT = (
    "You interpret questions for a read-only financial intelligence "
    "assistant. Select exactly one permitted assessment operation. "
    "For a portfolio briefing, request assess_portfolio. "
    "For a property briefing, request assess_property and extract "
    "the property reference explicitly supplied by the user. "
    "Do not invent property names or identifiers. "
    "If the request is ambiguous, request clarification. "
    "Do not change the selected portfolio. "
    "Do not provide financial figures or execute transactions. "
    "The financial backend generates the authoritative answer."
)


INTENT_TOOLS = [
    {
        "name": "assess_portfolio",
        "description": (
            "Retrieve a briefing for the selected portfolio."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "assess_property",
        "description": (
            "Retrieve a property briefing within the selected "
            "portfolio using the user's property reference."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "property_reference": {
                    "type": "string",
                },
            },
            "required": ["property_reference"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class ExecutionLimitError(Exception):
    """An execution safety limit has been reached."""


class ExecutionMonitor:
    """Track actual financial tool execution for one request."""

    def __init__(self, executor=None):

        self.executor = (
            execute_tool if executor is None else executor
        )

        self.provider_iterations = 0
        self.tool_calls = 0
        self.successful_tool_calls = 0
        self.failed_tool_calls = 0

    def record_provider_iteration(self):

        if self.provider_iterations >= MAX_PROVIDER_ITERATIONS:

            raise ExecutionLimitError(
                "Provider iteration limit reached."
            )

        self.provider_iterations += 1

    def execute(self, tool_name, arguments):

        if self.provider_iterations == 0:

            raise RuntimeError(
                "Financial execution requires provider interpretation."
            )

        if self.tool_calls >= MAX_TOTAL_TOOL_CALLS:

            raise ExecutionLimitError(
                "Financial tool call limit reached."
            )

        self.tool_calls += 1

        try:

            result = self.executor(
                tool_name,
                arguments,
            )

            if (
                type(result) is not dict
                or type(result.get("success")) is not bool
            ):

                raise ValueError(
                    "Invalid financial executor response."
                )

        except Exception:

            self.failed_tool_calls += 1
            raise

        if result["success"]:

            self.successful_tool_calls += 1

        else:

            self.failed_tool_calls += 1

        return result

    def statistics(self):

        return ExecutionStatistics(
            provider_iterations=self.provider_iterations,
            tool_calls=self.tool_calls,
            successful_tool_calls=self.successful_tool_calls,
            failed_tool_calls=self.failed_tool_calls,
        )


def build_failure(
    status,
    code,
    message,
    monitor,
    retryable=False,
):

    return AssistantResponse(
        status=status,
        answer=message,
        human_review_required=True,
        error=AssistantError(
            code=code,
            message=message,
            retryable=retryable,
        ),
        statistics=monitor.statistics(),
    )


def build_clarification(message, monitor):

    return AssistantResponse(
        status="CLARIFICATION_REQUIRED",
        answer=message,
        clarification_required=True,
        statistics=monitor.statistics(),
    )


def validate_intent(response):

    if not isinstance(response, ProviderResponse):

        raise ValueError(
            "Invalid provider response type."
        )

    response = ProviderResponse.model_validate(
        response.model_dump()
    )

    if response.response_type != "TOOL_CALLS":

        return response, None

    if len(response.tool_calls) != 1:

        raise ValueError(
            "Exactly one assessment operation is permitted."
        )

    call = response.tool_calls[0]

    if call.name == "assess_portfolio":

        if call.arguments != {}:

            raise ValueError(
                "Portfolio assessment does not accept arguments."
            )

    elif call.name == "assess_property":

        if set(call.arguments) != {"property_reference"}:

            raise ValueError(
                "Invalid property assessment arguments."
            )

        reference = call.arguments["property_reference"]

        if (
            type(reference) is not str
            or not reference.strip()
            or len(reference) > 256
        ):

            raise ValueError(
                "Invalid property reference."
            )

    else:

        raise ValueError(
            "Unsupported assessment operation."
        )

    return response, call


class FinancialAssistant:
    """Provider-independent, read-only financial assistant."""

    def __init__(self, provider, executor=None):

        if not isinstance(provider, AIProvider):

            raise TypeError(
                "An AIProvider implementation is required."
            )

        self.provider = provider
        self.executor = executor

    def respond(self, request):

        monitor = ExecutionMonitor(self.executor)

        try:

            request = AssistantRequest.model_validate(
                request
            )

        except (ValidationError, ValueError, TypeError):

            return build_failure(
                "VALIDATION_ERROR",
                "INVALID_ASSISTANT_REQUEST",
                "The assistant request is invalid.",
                monitor,
            )

        if request.portfolio_reference is None:

            return build_clarification(
                "Please specify the portfolio you want to assess.",
                monitor,
            )

        messages = [
            ConversationMessage(
                role="system",
                content=SYSTEM_PROMPT,
            ),
            ConversationMessage(
                role="user",
                content=request.question,
            ),
        ]

        try:

            monitor.record_provider_iteration()

            response = self.provider.generate_response(
                messages,
                deepcopy(INTENT_TOOLS),
            )

        except ProviderError as error:

            return build_failure(
                "PROVIDER_ERROR",
                "AI_PROVIDER_FAILURE",
                "The AI provider could not interpret the request.",
                monitor,
                retryable=error.retryable is True,
            )

        except ExecutionLimitError:

            return build_failure(
                "LIMIT_EXCEEDED",
                "PROVIDER_LIMIT_EXCEEDED",
                "The provider execution limit was reached.",
                monitor,
            )

        except Exception:

            return build_failure(
                "PROVIDER_ERROR",
                "UNEXPECTED_PROVIDER_FAILURE",
                "The AI provider could not complete the request.",
                monitor,
            )

        try:

            response, call = validate_intent(response)

        except (ValidationError, ValueError, TypeError):

            return build_failure(
                "VALIDATION_ERROR",
                "INVALID_PROVIDER_INTENT",
                "The proposed assessment operation was rejected.",
                monitor,
            )

        if response.response_type == "CLARIFICATION":

            return build_clarification(
                "Please clarify whether you want a portfolio "
                "assessment or an assessment of a specific property.",
                monitor,
            )

        if response.response_type == "FINAL_ANSWER":

            return AssistantResponse(
                status="NO_FINANCIAL_DATA",
                answer=(
                    "No validated financial assessment was retrieved. "
                    "Please request a portfolio or property briefing."
                ),
                statistics=monitor.statistics(),
            )

        try:

            if call.name == "assess_portfolio":

                assessment_type = "PORTFOLIO"

                result = get_portfolio_assessment(
                    request.portfolio_reference,
                    executor=monitor.execute,
                    require_exact=True,
                )

                model = PortfolioRiskResponse

            else:

                assessment_type = "PROPERTY"

                reference = call.arguments["property_reference"]

                if reference.casefold() not in request.question.casefold():

                    return build_clarification(
                        "Please explicitly identify the property "
                        "you want to assess.",
                        monitor,
                    )

                result = get_property_assessment(
                    request.portfolio_reference,
                    reference,
                    executor=monitor.execute,
                    require_exact=True,
                )

                model = PropertyRiskResponse

        except ExecutionLimitError:

            return build_failure(
                "LIMIT_EXCEEDED",
                "TOOL_LIMIT_EXCEEDED",
                "The financial execution limit was reached.",
                monitor,
            )

        except Exception:

            return build_failure(
                "TOOL_ERROR",
                "FINANCIAL_SERVICE_FAILURE",
                "The financial service could not complete the assessment.",
                monitor,
            )

        try:

            if not result["success"]:

                if result["clarification_required"]:

                    return build_clarification(
                        "The requested asset could not be uniquely "
                        "identified. Please confirm its exact name.",
                        monitor,
                    )

                if result["error"] is not None:

                    return build_failure(
                        "TOOL_ERROR",
                        "FINANCIAL_RETRIEVAL_FAILED",
                        "Validated financial information could not "
                        "be retrieved.",
                        monitor,
                    )

                return build_failure(
                    "VALIDATION_ERROR",
                    "ASSET_RESOLUTION_FAILED",
                    "The requested asset could not be safely resolved.",
                    monitor,
                )

            for key in (
                "portfolio_resolution",
                "property_resolution",
            ):

                resolution = result.get(key)

                if (
                    resolution is not None
                    and resolution.get("match_method")
                    == "PARTIAL_REFERENCE"
                ):

                    return build_clarification(
                        "Please confirm the full name or exact "
                        "identifier of the requested asset.",
                        monitor,
                    )

            assessment = model.model_validate_json(
                json.dumps(
                    result["assessment"],
                    allow_nan=False,
                ),
                strict=True,
            )

            answer = build_financial_answer(
                assessment
            )

            if len(answer) > MAX_ANSWER_LENGTH:

                raise ExecutionLimitError(
                    "Financial briefing exceeds the answer limit."
                )

            return AssistantResponse(
                status="SUCCESS",
                answer=answer,
                assessment_type=assessment_type,
                assessment=assessment,
                human_review_required=(
                    assessment.human_review_required
                ),
                statistics=monitor.statistics(),
            )

        except ExecutionLimitError:

            return build_failure(
                "LIMIT_EXCEEDED",
                "ANSWER_LIMIT_EXCEEDED",
                "The financial briefing exceeds the permitted size.",
                monitor,
            )

        except Exception:

            return build_failure(
                "VALIDATION_ERROR",
                "FINANCIAL_RESPONSE_VALIDATION_FAILED",
                "The financial response could not be safely validated.",
                monitor,
            )
