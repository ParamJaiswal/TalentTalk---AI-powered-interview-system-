from sentence_transformers import SentenceTransformer

class LocalSentenceTransformerEmbeddings:
    """
    Minimal local embeddings wrapper compatible with langchain/chroma usage.
    Methods:
      - embed_documents(list[str]) -> list[list[float]]
      - embed_query(str) -> list[float]
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # lightweight model suitable for CPU demos
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        """
        Encode a list of texts and return a list of embedding vectors (as lists of floats).
        """
        embs = self.model.encode(texts, show_progress_bar=False)
        return [list(map(float, e)) for e in embs]

    def embed_query(self, text):
        """
        Encode a single query and return the embedding vector (list[float]).
        """
        v = self.model.encode([text], show_progress_bar=False)[0]
        return list(map(float, v))