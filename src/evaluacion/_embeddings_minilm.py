"""Adaptador de LangChain para el MiniLM verificado del proyecto."""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from src import modelos

_DISPOSITIVO = "cpu"


class EmbeddingsMiniLM(Embeddings):
    model = modelos.MODELO_EMBEDDING_TEXTO

    def __init__(self) -> None:
        self._cargado = modelos.cargar_minilm(dispositivo=_DISPOSITIVO)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # Conserva el preprocesamiento de HuggingFaceEmbeddings.
        textos = [texto.replace("\n", " ") for texto in texts]
        return self._cargado.modelo.encode(
            textos, normalize_embeddings=True, show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def configuracion(self) -> dict[str, str | int]:
        return {
            "modelo": self.model,
            "revision": self._cargado.revision,
            "sha256": self._cargado.sha256,
            "dimension": modelos.DIM_EMBEDDING_TEXTO,
            "normalizacion": "l2",
            "dispositivo": _DISPOSITIVO,
            "limite_tokens": int(self._cargado.modelo.max_seq_length),
        }
