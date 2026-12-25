from fastapi import APIRouter, Depends, HTTPException

from database import DATABASE_PATH
from financial_models import (
    PropertyRiskResponse,
    PortfolioRiskResponse,
)

from property_risk_assessment import assess_property_risk
from portfolio_risk_assessment import assess_portfolio_risk
from api_errors import (
    FinancialValidationErrorResponse,
    APIResponseValidationError,
)

from asset_models import (
    PortfolioResponse,
    PropertyResponse,
    ValuationResponse,
    PortfolioSummaryResponse,
    ErrorResponse,
)

from repositories import (
    list_portfolios,
    list_properties,
    get_property,
    get_latest_valuation,
    get_valuation_history,
    get_portfolio_summary,
)


router = APIRouter(
    tags=["Asset Intelligence"],
    responses={
        500: {
            "model": APIResponseValidationError,
            "description": "API response validation failed",
        }
    },
)


def get_database_path():
    """Provide the database path for API requests."""
    return DATABASE_PATH


@router.get(
    "/portfolios",
    response_model=list[PortfolioResponse],
)
def read_portfolios(
    db_path=Depends(get_database_path)
):
    """Retrieve all available portfolios."""

    return list_portfolios(db_path)


@router.get(
    "/portfolios/{portfolio_id}/summary",
    response_model=PortfolioSummaryResponse,
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Portfolio not found",
        },
        500: {
            "model": FinancialValidationErrorResponse,
            "description": "Financial data validation failed",
        },
    },
)
def read_portfolio_summary(
    portfolio_id: str,
    db_path=Depends(get_database_path)
):
    """Retrieve the current portfolio valuation summary."""

    summary = get_portfolio_summary(
        portfolio_id,
        db_path
    )

    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found"
        )

    return summary


@router.get(
    "/portfolios/{portfolio_id}/properties",
    response_model=list[PropertyResponse],
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Portfolio not found",
        }
    },
)
def read_portfolio_properties(
    portfolio_id: str,
    db_path=Depends(get_database_path)
):
    """Retrieve properties belonging to a portfolio."""

    portfolios = list_portfolios(db_path)

    portfolio_exists = any(
        portfolio["id"] == portfolio_id
        for portfolio in portfolios
    )

    if not portfolio_exists:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found"
        )

    return list_properties(
        portfolio_id,
        db_path
    )


@router.get(
    "/properties/{property_id}",
    response_model=PropertyResponse,
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Property not found",
        }
    },
)
def read_property(
    property_id: str,
    db_path=Depends(get_database_path)
):
    """Retrieve individual property information."""

    property_data = get_property(
        property_id,
        db_path
    )

    if property_data is None:
        raise HTTPException(
            status_code=404,
            detail="Property not found"
        )

    return property_data


@router.get(
    "/properties/{property_id}/valuation",
    response_model=ValuationResponse,
    responses={
        404: {
            "model": ErrorResponse,
            "description": (
                "Property not found or no applicable "
                "valuation available"
            ),
        }
    },
)
def read_property_valuation(
    property_id: str,
    db_path=Depends(get_database_path)
):
    """Retrieve the latest applicable property valuation."""

    property_data = get_property(
        property_id,
        db_path
    )

    if property_data is None:
        raise HTTPException(
            status_code=404,
            detail="Property not found"
        )

    valuation = get_latest_valuation(
        property_id,
        db_path
    )

    if valuation is None:
        raise HTTPException(
            status_code=404,
            detail="No applicable valuation available"
        )

    return valuation


@router.get(
    "/properties/{property_id}/valuations",
    response_model=list[ValuationResponse],
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Property not found",
        }
    },
)
def read_property_valuations(
    property_id: str,
    db_path=Depends(get_database_path)
):
    """Retrieve the property's valuation history."""

    property_data = get_property(
        property_id,
        db_path
    )

    if property_data is None:
        raise HTTPException(
            status_code=404,
            detail="Property not found"
        )

    return get_valuation_history(
        property_id,
        db_path
    )


@router.get(
    "/portfolios/{portfolio_id}/risk",
    response_model=PortfolioRiskResponse,
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Portfolio not found",
        },
        500: {
            "model": FinancialValidationErrorResponse,
            "description": "Financial data validation failed",
        },
    },
)
def read_portfolio_risk(
    portfolio_id: str,
    db_path=Depends(get_database_path),
):
    """Retrieve the current portfolio financial risk assessment."""

    assessment = assess_portfolio_risk(
        portfolio_id,
        db_path,
    )

    if assessment is None:
        raise HTTPException(
            status_code=404,
            detail="Portfolio not found",
        )

    return assessment


@router.get(
    "/properties/{property_id}/risk",
    response_model=PropertyRiskResponse,
    responses={
        404: {
            "model": ErrorResponse,
            "description": "Property not found",
        },
        500: {
            "model": FinancialValidationErrorResponse,
            "description": "Financial data validation failed",
        },
    },
)
def read_property_risk(
    property_id: str,
    db_path=Depends(get_database_path),
):
    """Retrieve the current property financial risk assessment."""

    assessment = assess_property_risk(
        property_id,
        db_path,
    )

    if assessment is None:
        raise HTTPException(
            status_code=404,
            detail="Property not found",
        )

    return assessment
