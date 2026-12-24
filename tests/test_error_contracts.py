import unittest

from main import app


class TestErrorContracts(unittest.TestCase):

    def setUp(self):
        self.schema = app.openapi()

        self.models = self.schema[
            "components"
        ]["schemas"]

        self.paths = self.schema["paths"]

        self.financial_path = (
            "/portfolios/{portfolio_id}/summary"
        )

        self.general_paths = [
            "/portfolios",
            "/portfolios/{portfolio_id}/properties",
            "/properties/{property_id}",
            "/properties/{property_id}/valuation",
            "/properties/{property_id}/valuations",
        ]

        self.all_paths = [
            self.financial_path,
            *self.general_paths,
        ]

    def get_response_schema(self, path, status_code):
        return self.paths[path]["get"]["responses"][
            str(status_code)
        ]["content"]["application/json"]["schema"]

    def test_error_models_registered(self):
        self.assertIn(
            "FinancialValidationErrorResponse",
            self.models,
        )

        self.assertIn(
            "APIResponseValidationError",
            self.models,
        )

    def test_all_endpoints_document_500(self):
        for path in self.all_paths:
            with self.subTest(path=path):
                self.assertIn(
                    "500",
                    self.paths[path]["get"]["responses"],
                )

    def test_financial_summary_error_schema(self):
        response_schema = self.get_response_schema(
            self.financial_path,
            500,
        )

        self.assertEqual(
            response_schema["$ref"],
            "#/components/schemas/"
            "FinancialValidationErrorResponse",
        )

    def test_general_endpoint_error_schemas(self):
        for path in self.general_paths:
            with self.subTest(path=path):
                response_schema = (
                    self.get_response_schema(path, 500)
                )

                self.assertEqual(
                    response_schema["$ref"],
                    "#/components/schemas/"
                    "APIResponseValidationError",
                )

    def test_financial_error_code(self):
        properties = self.models[
            "FinancialValidationErrorResponse"
        ]["properties"]

        self.assertEqual(
            properties["error_code"]["const"],
            "FINANCIAL_DATA_VALIDATION_FAILED",
        )

        self.assertEqual(
            properties["error_code"]["default"],
            "FINANCIAL_DATA_VALIDATION_FAILED",
        )

    def test_general_error_code(self):
        properties = self.models[
            "APIResponseValidationError"
        ]["properties"]

        self.assertEqual(
            properties["error_code"]["const"],
            "API_RESPONSE_VALIDATION_FAILED",
        )

        self.assertEqual(
            properties["error_code"]["default"],
            "API_RESPONSE_VALIDATION_FAILED",
        )

    def test_human_review_required(self):
        model_names = [
            "FinancialValidationErrorResponse",
            "APIResponseValidationError",
        ]

        for model_name in model_names:
            with self.subTest(model=model_name):
                field = self.models[model_name][
                    "properties"
                ]["human_review_required"]

                self.assertEqual(
                    field["type"],
                    "boolean",
                )

                self.assertIs(
                    field["const"],
                    True,
                )

                self.assertIs(
                    field["default"],
                    True,
                )

    def test_error_response_fields(self):
        model_names = [
            "FinancialValidationErrorResponse",
            "APIResponseValidationError",
        ]

        for model_name in model_names:
            with self.subTest(model=model_name):
                properties = self.models[
                    model_name
                ]["properties"]

                self.assertEqual(
                    set(properties.keys()),
                    {
                        "detail",
                        "error_code",
                        "human_review_required",
                    },
                )

    def test_existing_404_schemas_preserved(self):
        paths_with_404 = [
            path
            for path in self.all_paths
            if path != "/portfolios"
        ]

        for path in paths_with_404:
            with self.subTest(path=path):
                response_schema = (
                    self.get_response_schema(path, 404)
                )

                self.assertEqual(
                    response_schema["$ref"],
                    "#/components/schemas/ErrorResponse",
                )

    def test_success_responses_preserved(self):
        for path in self.all_paths:
            with self.subTest(path=path):
                self.assertIn(
                    "200",
                    self.paths[path]["get"]["responses"],
                )


if __name__ == "__main__":
    unittest.main()