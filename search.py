import numpy as np
from sklearn.linear_model import LogisticRegression
from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings

class SearchAndRerank:
    def __init__(self):
        self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        # Allow deserialization of the custom index
        self.db = FAISS.load_local("faiss_index", self.embeddings, allow_dangerous_deserialization=True)
        self.retriever = self.db.as_retriever(search_kwargs={"k": 20})
        
        # Manually reconstruct the docstore for BM25
        self.chunked_docs = [doc for doc_id, doc in self.db.docstore._dict.items()]

        # Initialize BM25
        tokenized_corpus = [doc.page_content.split(" ") for doc in self.chunked_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Initialize a simple learned reranker (optional)
        self.reranker_model = self._train_simple_reranker()

    def _train_simple_reranker(self):
        # In a real-world scenario, you would have a labeled dataset for training.
        # Here, we'll create a dummy model for demonstration purposes.
        X_train = np.random.rand(10, 3) # Adjusted for 3 features
        y_train = np.random.randint(0, 2, 10)
        model = LogisticRegression()
        model.fit(X_train, y_train)
        return model

    def search(self, query, k=5, mode="hybrid"):
        # Baseline vector search
        results_with_scores = self.db.similarity_search_with_score(query, k=20)
        results = [doc for doc, score in results_with_scores]
        
        if mode == "baseline":
            return self.format_results(results_with_scores, k)

        # Reranking
        if mode == "hybrid":
            reranked_results = self._hybrid_rerank(query, results_with_scores)
        elif mode == "learned":
            reranked_results = self._learned_rerank(query, results_with_scores)
        else:
            raise ValueError("Invalid mode. Choose from 'baseline', 'hybrid', or 'learned'.")
            
        # Since reranking changes the order, we can't use original scores.
        # We return the reranked documents without scores for now.
        return self.format_reranked_results(reranked_results, k)
        
    def _hybrid_rerank(self, query, results_with_scores):
        tokenized_query = query.split(" ")
        
        # Get BM25 scores for all documents in the corpus
        all_doc_indices = {doc.page_content: i for i, doc in enumerate(self.chunked_docs)}
        
        combined_scores = []
        for doc, vector_score in results_with_scores:
            doc_index = all_doc_indices.get(doc.page_content)
            if doc_index is not None:
                bm25_score = self.bm25.get_scores(tokenized_query)[doc_index]
                # Normalize and combine scores (you can tune the weights)
                combined_score = (0.5 * (1 - vector_score)) + (0.5 * bm25_score)
                combined_scores.append((doc, combined_score))
            
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in combined_scores]
        
    def _learned_rerank(self, query, results_with_scores):
        # This part remains largely conceptual without a real training set
        # For demonstration, it will just sort by vector score
        results_with_scores.sort(key=lambda x: x[1])
        return [doc for doc, score in results_with_scores]

    def format_results(self, results_with_scores, k):
        formatted = []
        for doc, score in results_with_scores[:k]:
            formatted.append({
                "text": doc.page_content,
                "source": doc.metadata.get('source', 'Unknown'),
                "score": 1 - score # Invert score so higher is better
            })
        return formatted
    
    def format_reranked_results(self, reranked_docs, k):
        formatted = []
        for doc in reranked_docs[:k]:
            formatted.append({
                "text": doc.page_content,
                "source": doc.metadata.get('source', 'Unknown'),
                "score": None # Score is not directly comparable after reranking
            })
        return formatted