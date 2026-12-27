"""Small CPU boundary checks for the instrumentation. No trained model or media required."""
from types import SimpleNamespace

import torch

from run_mixed import ObservedDual, RecordingReference, ev

def test_rank_boundary():
    for n in (24, 25):
        clean = torch.zeros(1024, 2)
        clean[512:512+n, 0] = 1
        clean[512+n:, 1] = 1
        ref = RecordingReference(ev.Reference(clean))
        mask = ref.flags(torch.tensor([[1., 0.]] * 64), 0.05)
        assert mask.sum().item() == (64 if n == 24 else 0)
        assert (ref.ranks == n + 1).all()

class Fixed:
    def __init__(self, n, start):
        self.result = (torch.arange(64) >= start) & (torch.arange(64) < start + n)
        self.ranks = torch.where(self.result, 1, 513)
    def flags(self, embedding, alpha):
        return self.result

def test_masks():
    # All-zero features keep the batch-level detector below both thresholds.
    x = torch.zeros(64, 2)
    feats = {s: SimpleNamespace(embedding=x) for s in "av"}
    runner = ObservedDual.__new__(ObservedDual)
    runner.config = ev.load_config("vggsound")
    total = 0
    for method in ("batch", "whole", "clip", "sample", "oracle"):
        runner.method = "sample" if method == "oracle" else method
        for a, v in ((11, 10), (12, 9), (12, 10)):
            runner.reference = None if method == "batch" else {"a": Fixed(a, 0), "v": Fixed(v, 32)}
            runner.oracle_masks = ({"a": torch.arange(64) == 1, "v": torch.arange(64) == 63}
                                   if method == "oracle" else None)
            route, masks = runner.route(feats)
            if method == "batch" or a <= 11 or v <= 9:
                assert route is None and masks is None and not any(runner.record["used"])
            else:
                assert route == "both"
                if method == "whole":
                    assert masks is None and runner.record["used"] == [3] * 64
                elif method == "clip":
                    assert torch.equal(masks["a"], masks["v"]) and int(masks["a"].sum()) == 22
                elif method == "sample":
                    assert int(masks["a"].sum()) == 12 and int(masks["v"].sum()) == 10
                else:
                    assert runner.record["used"].count(1) == runner.record["used"].count(2) == 1
            total += 1
    print(f"Verified {total} count/mask cases, including oracle isolation and disjoint flags.")

if __name__ == "__main__":
    test_rank_boundary()
    print("Verified the rank-25/rank-26 boundary.")
    test_masks()
