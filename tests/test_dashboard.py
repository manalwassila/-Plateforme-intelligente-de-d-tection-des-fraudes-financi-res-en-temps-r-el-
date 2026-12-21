import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]


class FraudDashboardTests(unittest.TestCase):
    def test_dashboard_renders_without_exceptions(self):
        app = AppTest.from_file(str(ROOT / "dashboard" / "app.py")).run()

        self.assertFalse(app.exception, [error.value for error in app.exception])
        subheadings = {element.value for element in app.subheader}
        self.assertIn("Rejeu simulé", subheadings)
        self.assertIn("Comparaison sur le jeu de test", subheadings)


if __name__ == "__main__":
    unittest.main()
