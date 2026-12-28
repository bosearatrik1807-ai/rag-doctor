
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    {
        "id": "DOC001",
        "text": "Customers can reset their password "
                "using the forgot password option."
    },
    {
        "id": "DOC002",
        "text": "Refunds are processed within "
                "five to seven business days."
    },
    {
        "id": "DOC003",
        "text": "Customer support is available "
                "Monday to Friday from 9 AM to 6 PM."
    }
]

texts = [doc["text"] for doc in documents]

vectorizer = TfidfVectorizer(stop_words="english")
document_vectors = vectorizer.fit_transform(texts)


def diagnose(query, threshold=0.12, top_k=3):

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        document_vectors
    )[0]

    ranked_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:

        results.append({
            "source": documents[index]["id"],
            "score": round(float(scores[index]), 4),
            "text": documents[index]["text"]
        })

    best_score = results[0]["score"]

    if best_score < threshold:

        return {
            "status": "LOW_CONFIDENCE",
            "answer": "Insufficient information found.",
            "results": results
        }

    return {
        "status": "SUCCESS",
        "answer": results[0]["text"],
        "results": results
    }
