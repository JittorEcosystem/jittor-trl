from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from jittor_trl_cuda.data import unpair_batch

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


def test_order_resets_for_each_map_batch():
    class Rows:
        column_names = ["chosen", "rejected", "prompt"]

        def map(self, batch_size=2):
            raise AssertionError("unexpected fallback")

        def __len__(self):
            return 5

        def __getitem__(self, key):
            return dict(prompt=list(range(5))[key], chosen=list("ABCDE")[key],
                        rejected=list("abcde")[key])

    rows = unpair_batch(Rows())
    assert "".join(row["completion"] for row in rows) == "ABabCDcdEe"
    assert [row["prompt"] for row in rows] == [0, 1, 0, 1, 2, 3, 2, 3, 4, 4]
    assert all(row["label"] == row["completion"].isupper() for row in rows)
