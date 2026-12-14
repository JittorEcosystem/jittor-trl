from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from unpair_batch import unpair_batch

def test_chosen_first():
    class Batch:
        column_names = ["chosen", "rejected", "prompt"]
        def __len__(self):
            return 2
        def __getitem__(self, key):
            assert key == slice(None)
            return dict(prompt=[1, 2], chosen=["A", "B"], rejected=["C", "D"])
    assert unpair_batch(Batch()) == [
        dict(prompt=p, completion=c, label=b)
        for p, c, b in zip([1, 2, 1, 2], "ABCD", [True, True, False, False])
    ]
