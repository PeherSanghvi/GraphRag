import hashlib, math, sys
sys.path.insert(0, "src")
import pytest

class FakeEmbedder:
    """Deterministic 384-d embedder for isolated tests ONLY (never in app)."""
    def encode(self, texts):
        out = []
        for t in texts:
            vec = [0.0] * 384
            for word in t.lower().split():
                h = int(hashlib.sha256(word.encode()).hexdigest(), 16)
                vec[h % 384] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out

@pytest.fixture
def embedder():
    return FakeEmbedder()

ABSTRACT = ("Metformin improves glycemic control in type 2 diabetes. "
            "Patients receiving metformin showed lower HbA1c levels. "
            "Insulin resistance decreased significantly after treatment. "
            "Cardiovascular outcomes were also monitored during the trial. "
            "Adverse events were mild and mostly gastrointestinal. "
            "The study concludes metformin remains first line therapy.")




