"""Test de fumée de l'application Streamlit."""
from streamlit.testing.v1 import AppTest

from conftest import ROOT


def test_app_demarre_sans_erreur():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4
