from fastapi import FastAPI
from pydantic import BaseModel
from search import SearchAndRerank

app = FastAPI()
search_rerank = SearchAndRerank()

class AskRequest(BaseModel):
    q: str
    k: int = 5
    mode: str = "hybrid" # baseline, hybrid, or learned

@app.post("/ask")
def ask(request: AskRequest):
    """
    Receives a question and returns an answer with contexts.
    """
    results = search_rerank.search(request.q, request.k, request.mode)
    
    # Simple logic to generate an answer or abstain
    answer = None
    if results and results[0]['score'] is not None and results[0]['score'] > 0.7: # Threshold
        answer = f"Based on the retrieved context, here is a possible answer: {results[0]['text']}"
    else:
        answer = "I am not confident enough to provide an answer based on the available information."

    return {
        "answer": answer,
        "contexts": results,
        "reranker_used": request.mode != "baseline"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)