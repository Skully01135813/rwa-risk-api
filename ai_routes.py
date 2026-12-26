import logging
import os

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request

from asset_routes import get_database_path

from ai_intelligence.assistant import FinancialAssistant
from ai_intelligence.local_tool_executor import LocalToolExecutor
from ai_intelligence.models import AssistantRequest, AssistantResponse
from ai_intelligence.openai_provider import OpenAIProvider
from ai_intelligence.provider import ProviderError


logger = logging.getLogger(__name__)


ASSISTANT_ENABLED_ENV = "RWA_ASSISTANT_ENABLED"

ALLOWED_LOCAL_HOSTS = frozenset({
    "127.0.0.1",
    "::1",
})


router = APIRouter(
    prefix="/assistant",
    tags=["Conversational AI"],
)


# --------------------------------------------------
# Endpoint activation and access control
# --------------------------------------------------

def is_assistant_enabled() -> bool:
    """Require explicit activation of the assistant API."""

    return os.environ.get(
        ASSISTANT_ENABLED_ENV, ""
    ) == "true"


def require_assistant_access(request: Request) -> None:
    """Restrict the development endpoint to local access."""

    if not is_assistant_enabled():
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ASSISTANT_DISABLED",
                "message": (
                    "The conversational assistant is disabled."
                ),
            },
        )

    if (
        request.client is None
        or request.client.host not in ALLOWED_LOCAL_HOSTS
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "code": "ASSISTANT_ACCESS_DENIED",
                "message": (
                    "Conversational assistant access is denied."
                ),
            },
        )


# --------------------------------------------------
# Provider initialization
# --------------------------------------------------

def create_assistant_provider():
    """Create a provider for an individual API request."""

    return OpenAIProvider()


# --------------------------------------------------
# Conversational AI endpoint
# --------------------------------------------------

@router.post(
    "/query",
    response_model=AssistantResponse,
    summary="Query the financial intelligence assistant",
    description=(
        "Submit a financial question and receive a validated "
        "conversational answer with structured financial data. "
        "This development endpoint is read-only and disabled "
        "unless explicitly enabled."
    ),
    dependencies=[Depends(require_assistant_access)],
    responses={
        403: {
            "description": "Assistant access denied",
        },
        503: {
            "description": (
                "Assistant disabled or provider unavailable"
            ),
        },
        500: {
            "description": (
                "Controlled assistant execution failure"
            ),
        },
    },
)
def query_assistant(
    query: AssistantRequest,
    db_path: Path = Depends(get_database_path),
) -> AssistantResponse:

    provider = None

    try:

        provider = create_assistant_provider()

        executor = LocalToolExecutor(db_path)

        assistant = FinancialAssistant(
            provider=provider,
            executor=executor,
        )

        result = assistant.respond(query)

        return AssistantResponse.model_validate(result)

    except ProviderError:

        logger.warning(
            "Assistant provider initialization or execution failed."
        )

        raise HTTPException(
            status_code=503,
            detail={
                "code": "ASSISTANT_PROVIDER_UNAVAILABLE",
                "message": (
                    "The conversational assistant provider "
                    "is unavailable."
                ),
                "human_review_required": True,
            },
        ) from None

    except Exception:

        logger.error(
            "Conversational assistant execution failed."
        )

        raise HTTPException(
            status_code=500,
            detail={
                "code": "ASSISTANT_EXECUTION_FAILED",
                "message": (
                    "The conversational assistant could not "
                    "complete the request."
                ),
                "human_review_required": True,
            },
        ) from None

    finally:

        if provider is not None:

            try:

                provider.close()

            except Exception:

                logger.error(
                    "Assistant provider cleanup failed."
                )