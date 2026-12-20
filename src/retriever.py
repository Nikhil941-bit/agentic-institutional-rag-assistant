import time
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class InstitutionalVectorRetriever:
    """Sliding-window chunker + sublinear TF-IDF cosine retriever."""

    def __init__(self, chunk_size=140, overlap=30, threshold=0.18):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.threshold = threshold
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
        )
        self.chunks_df = pd.DataFrame()
        self.tfidf_matrix = None

    def _chunk_text(self, text):
        words = str(text).split()
        step = max(1, self.chunk_size - self.overlap)
        chunks = []
        for start in range(0, len(words), step):
            segment = " ".join(words[start : start + self.chunk_size])
            if segment.strip():
                chunks.append(segment)
            if start + self.chunk_size >= len(words):
                break
        return chunks

    def build_index(self, docs_df):
        records = []
        for _, row in docs_df.iterrows():
            combined = f"{row['title']}. {row['content']}"
            for idx, chunk in enumerate(self._chunk_text(combined)):
                records.append(
                    {
                        "doc_id": row["doc_id"],
                        "title": row["title"],
                        "category": row["category"],
                        "date": row["date"],
                        "chunk_id": f"{row['doc_id']}_C{idx + 1}",
                        "text": chunk,
                    }
                )
        self.chunks_df = pd.DataFrame(records)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.chunks_df["text"])
        return len(self.chunks_df)

    def search(self, query_text, top_k=3, category_filter=None):
        t0 = time.perf_counter()
        q_vec = self.vectorizer.transform([query_text])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        if category_filter and category_filter != "ALL":
            mask = (self.chunks_df["category"] == category_filter).to_numpy()
            scores = np.where(mask, scores, -1.0)

        top_indices = np.argsort(scores)[::-1][:top_k]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        hits = []
        seen_docs = set()
        for rank, idx in enumerate(top_indices, start=1):
            sc = float(scores[idx])
            if sc < 0:
                continue
            row = self.chunks_df.iloc[idx]
            if row["doc_id"] not in seen_docs:
                seen_docs.add(row["doc_id"])
                hits.append(
                    {
                        "rank": rank,
                        "doc_id": row["doc_id"],
                        "chunk_id": row["chunk_id"],
                        "title": row["title"],
                        "category": row["category"],
                        "date": row["date"],
                        "score": round(sc, 4),
                        "excerpt": row["text"],
                    }
                )

        top_score = hits[0]["score"] if hits else 0.0
        return {
            "query": query_text,
            "top_score": top_score,
            "passed_threshold": top_score >= self.threshold,
            "latency_ms": latency_ms,
            "hits": hits,
        }
