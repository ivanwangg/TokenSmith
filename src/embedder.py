import numpy as np
from typing import List, Union
from tqdm import tqdm
import os

# Optional imports
try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

try:
    from sentence_transformers import SentenceTransformer as HFModel
except ImportError:
    HFModel = None


class SentenceTransformer:
    def __init__(self, model_path: str, n_ctx: int = 40960, n_threads: int = None):
        """
        Unified embedder: supports GGUF models (llama_cpp) and Hugging Face models.
        """
        self.model_path = model_path
        self._embedding_dimension = None

        # Detect if this is a Hugging Face model
        if not model_path.endswith(".gguf"):
            if HFModel is None:
                raise ImportError("Install sentence-transformers to use Hugging Face models.")
            print(f"Loading Hugging Face embedding model: {model_path}")
            self.model = HFModel(model_path)
            # Compute embedding dimension from a dummy vector
            self._embedding_dimension = len(self.model.encode("test", convert_to_numpy=True))
            print(f"Model loaded. Embedding dimension: {self._embedding_dimension}")
        else:
            if Llama is None:
                raise ImportError("Install llama_cpp to use GGUF models.")
            if not os.path.exists(model_path):
                raise ValueError(f"GGUF model path does not exist: {model_path}")
            print(f"Loading GGUF model with n_ctx={n_ctx}, n_threads={n_threads}")
            self.model = Llama(
                model_path=model_path,
                n_ctx=n_ctx,
                n_threads=n_threads,
                embedding=True,
                verbose=False,
                n_batch=512,
                use_mmap=True,
                logits_all=True
            )
            # Compute embedding dimension lazily
            _ = self.embedding_dimension
            print(f"GGUF model loaded. Embedding dimension: {self._embedding_dimension}")

    @property
    def embedding_dimension(self) -> int:
        """Get embedding dimension (cached after first call)."""
        if self._embedding_dimension is None:
            test_embedding = self.model.create_embedding("test")['data'][0]['embedding']
            self._embedding_dimension = len(test_embedding)
        return self._embedding_dimension

    def encode(self, 
               texts: Union[str, List[str]], 
               batch_size: int = 32,
               normalize: bool = False,
               show_progress_bar: bool = False) -> np.ndarray:
        """Encode texts into embeddings."""
        if isinstance(texts, str):
            texts = [texts]
            
        if not texts:
            return np.array([], dtype=np.float32).reshape(0, -1)
        
        print(f"Encoding {len(texts)} texts with batch_size={batch_size}")
        
        embeddings = []

        # Hugging Face embedding path
        if not self.model_path.endswith(".gguf"):
            vecs = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=show_progress_bar)
            if normalize:
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1e-12, norms)
                vecs = vecs / norms
            return vecs

        # GGUF embedding path
        num_batches = (len(texts) + batch_size - 1) // batch_size

        for i in tqdm(range(num_batches), desc="Encoding", disable=not show_progress_bar):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, len(texts))
            batch_texts = texts[start_idx:end_idx]
            
            batch_embeddings = []
            for text in batch_texts:
                try:
                    embedding = self.model.create_embedding(text)['data'][0]['embedding']
                    batch_embeddings.append(embedding)
                except Exception as e:
                    print(f"Error encoding text: {e}")
                    batch_embeddings.append([0.0] * self.embedding_dimension)
			
            if len(batch_embeddings) != len(batch_texts):
                batch_embeddings.extend([[0.0] * self.embedding_dimension] * (len(batch_texts) - len(batch_embeddings)))
			
            embeddings.extend(batch_embeddings)
                
        vecs = np.array(embeddings, dtype=np.float32)
        
        # Normalize if requested
        if normalize:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1e-12, norms)
            vecs = vecs / norms
            
        return vecs

    def embed_one(self, text: str, normalize: bool = False) -> List[float]:
        """Encode single text and return as list."""
        return self.encode([text], normalize=normalize)[0].tolist()

    def get_sentence_embedding_dimension(self) -> int:
        """Get the dimension of embeddings (compatibility method)."""
        return self.embedding_dimension
