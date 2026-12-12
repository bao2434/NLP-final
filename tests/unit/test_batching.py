import threading
import time

from claimsqa.models.batching import BatchingGenerator
from claimsqa.models.generator import Generator, GenParams, GenResult


class _Echo(Generator):
    name = "echo"
    fingerprint = {"backend": "echo"}

    def __init__(self):
        self.batches: list[list[tuple[list[str], GenParams]]] = []

    def generate(self, prompts, params, json_schema=None):
        return [GenResult(text=f"{p}|{params.max_new_tokens}") for p in prompts]

    def generate_many(self, requests):
        self.batches.append([(p, params) for p, params, _ in requests])
        time.sleep(0.05)
        return [self.generate(p, params) for p, params, _ in requests]


def test_single_worker_passes_through():
    inner = _Echo()
    g = BatchingGenerator(inner)
    assert [r.text for r in g.generate(["a", "b"], GenParams(7))] == ["a|7", "b|7"]
    assert g.generate([], GenParams(7)) == [] and len(inner.batches) == 1
    assert g.fingerprint == {"backend": "echo"}


def test_parallel_calls_are_merged_and_each_gets_its_own_results():
    inner = _Echo()
    g = BatchingGenerator(inner, max_wait=5.0)
    g.set_workers(4)
    out: dict[int, list[str]] = {}

    def call(i):
        out[i] = [r.text for r in g.generate([f"q{i}-0", f"q{i}-1"], GenParams(10 + i))]

    ts = [threading.Thread(target=call, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert out == {i: [f"q{i}-0|{10 + i}", f"q{i}-1|{10 + i}"] for i in range(4)}
    assert len(inner.batches) == 1 and len(inner.batches[0]) == 4  # one backend call


def test_waits_at_most_max_wait_for_missing_workers():
    inner = _Echo()
    g = BatchingGenerator(inner, max_wait=0.2)
    g.set_workers(3)                     # the other two never call
    t0 = time.monotonic()
    assert [r.text for r in g.generate(["x"], GenParams(1))] == ["x|1"]
    assert time.monotonic() - t0 < 2


def test_backend_error_reaches_every_caller():
    class _Bad(_Echo):
        def generate_many(self, requests):
            raise RuntimeError("boom")

    g = BatchingGenerator(_Bad(), max_wait=5.0)
    g.set_workers(2)
    errors = []

    def call():
        try:
            g.generate(["a"], GenParams(1))
        except RuntimeError as e:
            errors.append(str(e))

    ts = [threading.Thread(target=call) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(10)
    assert errors == ["boom", "boom"]


def test_workers_stay_in_step_after_a_late_start():
    """B queues while A's batch runs; when it ends, B must wait for A's next request instead of
    going alone (which would leave A and B alternating, one per batch, forever)."""
    class _Slow(_Echo):
        def generate_many(self, requests):
            self.batches.append([(p, params) for p, params, _ in requests])
            time.sleep(0.4)
            return [self.generate(p, params) for p, params, _ in requests]

    inner = _Slow()
    g = BatchingGenerator(inner, max_wait=0.15)
    g.set_workers(2)

    def worker(name, delay):
        time.sleep(delay)
        for i in range(4):
            g.generate([f"{name}{i}"], GenParams(1))
            time.sleep(0.05)  # parsing etc. between a question's LLM calls

    ts = [threading.Thread(target=worker, args=("a", 0.0)),
          threading.Thread(target=worker, args=("b", 0.3))]
    for t in ts:
        t.start()
    for t in ts:
        t.join(20)
    # a0 alone (b not started yet), then a and b together: 5 calls; out of step would be ~8
    assert len(inner.batches) <= 5, [len(b) for b in inner.batches]
