import pytest

from model_evolution.evaluation import Benchmark, BenchmarkCase, DeterministicEvaluator, RegressionGate


def test_deterministic_evaluation_and_regression_gate():
    benchmark = Benchmark([BenchmarkCase("one", "reasoning", "prompt", ("correct",)), BenchmarkCase("two", "coding", "code", ("def",))])
    evaluator = DeterministicEvaluator()
    baseline = evaluator.run(benchmark, "base", lambda prompt, temperature: "correct def")
    candidate = evaluator.run(benchmark, "candidate", lambda prompt, temperature: "correct")
    passed, details = RegressionGate().compare(baseline, candidate)
    assert not passed and details["dimension_deltas"]["coding"] == -1.0


def test_rejects_cross_benchmark_comparison():
    evaluator = DeterministicEvaluator()
    first = evaluator.run(Benchmark([BenchmarkCase("one", "x", "x", ("x",))]), "a", lambda *_: "x")
    second = evaluator.run(Benchmark([BenchmarkCase("two", "x", "x", ("x",))]), "b", lambda *_: "x")
    with pytest.raises(ValueError, match="different benchmark"):
        RegressionGate().compare(first, second)
