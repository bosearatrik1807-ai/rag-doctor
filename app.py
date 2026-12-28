
from fastapi import FastAPI
from pydantic import BaseModel
from ragdoctor.rag_doctor import diagnose
from pydantic import BaseModel
from typing import List
from ragdoctor.evaluator import evaluate_retrieval

class EvaluationRequest(BaseModel):
    retrieved: List[str]
    relevant: List[str]


app = FastAPI(title="RAG Doctor API")


class Query(BaseModel):
    question: str

@app.post("/evaluate")
def evaluate(request: EvaluationRequest):
    return evaluate_retrieval(
        request.retrieved,
        request.relevant
    )

@app.post("/diagnose")
def diagnose_query(query: Query):
    return diagnose(query.question)


@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/")
def home():
    return {
        "project": "RAG Doctor",
        "status": "running",
        "documentation": "/docs",
        "health": "/health"
    }