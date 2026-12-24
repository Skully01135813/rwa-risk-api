import unittest

from main import AssetInput, calculate_risk


class TestRiskCalculation(unittest.TestCase):

    def setUp(self):
        self.asset = AssetInput(
            purchasePrice=500000,
            monthlyRent=2500,
            annualExpenses=9600,
            vacancyRate=0.1,
            locationScore=7,
            marketTrend=0.2,
            propertyTypeScore=0.8,
            daysOnMarket=45,
            LTV=0.7,
        )

    def test_baseline_risk_score(self):
        result = calculate_risk(self.asset)
        self.assertEqual(result["riskScore"], 38.56)

    def test_rental_yield(self):
        result = calculate_risk(self.asset)
        self.assertEqual(result["yield"], 4.08)

    def test_confidence_score(self):
        result = calculate_risk(self.asset)
        self.assertEqual(result["confidence"], 1.0)

    def test_risk_breakdown(self):
        result = calculate_risk(self.asset)

        expected = {
            "incomeRisk": 33.6,
            "marketRisk": 34.0,
            "liquidityRisk": 21.5,
            "leverageRisk": 70.0,
        }

        self.assertEqual(result["breakdown"], expected)

    def test_higher_leverage_increases_risk(self):
        baseline = calculate_risk(self.asset)

        higher_leverage = self.asset.model_copy(
            update={"LTV": 0.9}
        )

        result = calculate_risk(higher_leverage)

        self.assertGreater(
            result["riskScore"],
            baseline["riskScore"],
        )

    def test_risk_score_within_bounds(self):
        result = calculate_risk(self.asset)

        self.assertGreaterEqual(result["riskScore"], 0)
        self.assertLessEqual(result["riskScore"], 100)


if __name__ == "__main__":
    unittest.main()