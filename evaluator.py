
def precision_at_k(retrieved, relevant, k=3):
    """
    Fraction of retrieved documents that
    are relevant within the first k results.
    """
    if k <= 0:
        raise ValueError("k must be positive")

    results = retrieved[:k]

    if not results:
        return 0.0

    relevant_count = sum(
        1 for doc in results if doc in relevant
    )

    return relevant_count / len(results)


def recall_at_k(retrieved, relevant, k=3):
    """
    Fraction of all relevant documents
    retrieved within the first k results.
    """
    if not relevant:
        return 0.0

    results = retrieved[:k]

    relevant_count = sum(
        1 for doc in results if doc in relevant
    )

    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):
    """
    Reciprocal rank of the first relevant result.
    """
    for rank, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1 / rank

    return 0.0


def evaluate_retrieval(retrieved, relevant, k=3):

    return {
        "precision_at_k": precision_at_k(
            retrieved, relevant, k
        ),
        "recall_at_k": recall_at_k(
            retrieved, relevant, k
        ),
        "mrr": reciprocal_rank(
            retrieved, relevant
        )
    }


if __name__ == "__main__":

    retrieved = ["DOC001", "DOC003", "DOC002"]
    relevant = {"DOC001", "DOC002"}

    print(
        evaluate_retrieval(
            retrieved,
            relevant,
            k=3
        )
    )
