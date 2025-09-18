# Industrial Safety Q&A Service

This project provides a simple question-answering service over a set of documents related to industrial and machine safety. It uses a combination of vector search and reranking to provide relevant answers.

## Setup

1.  **Clone the repository:**

    ```bash
    git clone <your-repo-url>
    cd qna-service
    ```

2.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

3.  **Download the data:**
    Place the 20 industrial safety PDFs into the `data/industrial-safety-pdfs/` directory.

## How to Run

1.  **Ingest the data:**

    ```bash
    python ingest.py
    ```

    This will create a `faiss_index` directory in your project root.

2.  **Start the API:**
    ```bash
    uvicorn api:app --reload
    ```
    The server will be running at `http://localhost:8000`.

## Example Requests

**Easy Question (Baseline):**

```bash
curl -X POST "http://localhost:8000/ask" \
-H "Content-Type: application/json" \
-d '{
    "q": "What are the primary hazards associated with industrial robots?",
    "k": 3,
    "mode": "baseline"
}'
```
