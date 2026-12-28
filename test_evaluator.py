
from ragdoctor.evaluator import evaluate_retrieval


def test_perfect_retrieval():

    result = evaluate_retrieval(
        ["DOC001", "DOC002"],
        {"DOC001", "DOC002"},
        k=2
    )

    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0


def test_irrelevant_documents():

    result = evaluate_retrieval(
        ["DOC003", "DOC004"],
        {"DOC001"},
        k=2
    )

    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] == 0.0
    assert result["mrr"] == 0.0


def test_partial_retrieval():

    result = evaluate_retrieval(
        ["DOC001", "DOC003", "DOC002"],
        {"DOC001", "DOC002"},
        k=3
    )

    assert round(result["precision_at_k"], 2) == 0.67
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
