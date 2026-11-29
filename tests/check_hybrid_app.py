"""
Loads the Streamlit app without a browser and checks the hybrid switch end to end. No key is needed:
the one question asked names a trial ID that is not in the corpus, which hybrid retrieval refuses before
any language model is called.

    python tests/check_hybrid_app.py        after python eval/ship_hybrid.py; about a minute
"""
import os
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))                                  # streamlit run adds the app's folder; the test runner does not
os.environ.setdefault("GROQ_API_KEY", "not-a-real-key")       # the client is built at start-up; it is never called here

app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
app.run()
assert not app.exception, app.exception
labels = [box.label for box in app.sidebar.checkbox]
if "Keyword search and trial-ID lookup (hybrid)" not in labels:
    sys.exit("The hybrid checkbox is not in the app. Run: python eval/ship_hybrid.py")
hybrid = next(box for box in app.sidebar.checkbox if box.label.startswith("Keyword search"))
assert hybrid.value is True, "the hybrid checkbox should be on by default"
print("ok    the app starts, and the hybrid checkbox is in the sidebar, on by default")

for mode in ("Agentic (CRAG)", "Baseline (single-shot)"):
    app.sidebar.radio[0].set_value(mode)
    app.text_input[0].set_value("What does trial NCT99999999 study?").run()
    assert not app.exception, app.exception
    warnings = [w.value for w in app.warning]
    assert any("similarity below threshold" in w for w in warnings), warnings
    assert app.metric[0].value == "0.000", app.metric[0].value
    print(f"ok    {mode}: a trial ID that is not in the corpus is refused before any model call")
print("PASS")
