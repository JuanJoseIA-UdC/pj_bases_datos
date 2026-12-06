"""Fragmentación de texto forense con el contrato de MiniLM del Bloque B.

Las funciones aceptan un ``modelo`` compatible con SentenceTransformer. En
Fixed Size y Sentence Aware se puede inyectar solo un ``tokenizador`` compatible
con Hugging Face, usando el tope publicado de 128 tokens totales. Si se pasan
ambos, el tokenizador debe pertenecer al modelo. Semantic requiere MiniLM.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections.abc import Callable
from typing import Any

import numpy as np

from src.rag.db import DIM_EMBEDDING_TEXTO, validar_estrategia
from src.rag.vectorizar_preguntas import cargar_modelo_texto

MAX_TOKENS_CONTENIDO = 120
MAX_SECUENCIA_MINILM = 128
OVERLAP_TOKENS = 16
MAX_ORACIONES = 5
UMBRAL_COSENO = 0.80

_FIN_ORACION = re.compile(r"(?:(?P<signo>[.!?…]+)[»”’\"')\]}]*(?=\s|$|[¿¡])|[\r\n])\s*")
_ABREVIATURA = re.compile(
    r"(?<![\w-])(?i:sr|sra|srta|dr|dra|ing|lic|prof|sres|no|nro|núm|n[.º°]+|"
    r"art|arts|cap|pág|págs|fol|fig|aprox|ref|av|tel|ud|uds|vs|a|p|ej|[ap]\.\s*m)\.$"
    r"|(?<![\w-])(?:[A-ZÁÉÍÓÚÜÑ]|EE|UU|(?:[A-ZÁÉÍÓÚÜÑ]\.)+[A-ZÁÉÍÓÚÜÑ])\.$"
)
_MARCADOR_LISTA = re.compile(r"\s*\d{1,3}\.")


def _tokenizar(texto: str, tokenizador: Any, **opciones: Any) -> Any:
    return tokenizador(texto, truncation=False, verbose=False, **opciones)


def contar_tokens(texto: str, tokenizador: Any, *, incluir_especiales: bool = False) -> int:
    """Cuenta los tokens reales del texto con o sin especiales, sin truncamiento."""
    return len(_tokenizar(texto, tokenizador, add_special_tokens=incluir_especiales)["input_ids"])


def _configurar(modelo: Any, tokenizador: Any) -> tuple[Any, int]:
    if modelo is None:
        if tokenizador is not None:
            return tokenizador, MAX_SECUENCIA_MINILM
        modelo = cargar_modelo_texto()
    if tokenizador is not None and tokenizador is not modelo.tokenizer:
        raise ValueError("Se requiere el tokenizador del mismo modelo MiniLM.")
    max_secuencia = int(modelo.max_seq_length)
    if max_secuencia <= 0:
        raise ValueError("max_seq_length debe ser positivo.")
    return modelo.tokenizer, max_secuencia


def _respeta_limites(texto: str, tokenizador: Any, max_secuencia: int) -> bool:
    return (
        contar_tokens(texto, tokenizador) <= MAX_TOKENS_CONTENIDO
        and contar_tokens(texto, tokenizador, incluir_especiales=True) <= max_secuencia
    )


def _respeta_limites_de_corte(texto: str, tokenizador: Any, max_secuencia: int) -> bool:
    # SentenceTransformer puede quitar espacios de los extremos antes de tokenizar.
    limpio = texto.strip()
    return _respeta_limites(texto, tokenizador, max_secuencia) and (
        limpio == texto or _respeta_limites(limpio, tokenizador, max_secuencia)
    )


def _cabe(texto: str, tokenizador: Any, max_secuencia: int) -> bool:
    return bool(texto.strip()) and _respeta_limites_de_corte(texto, tokenizador, max_secuencia)


def _cortes_por_token(texto: str, tokenizador: Any) -> list[int]:
    if not getattr(tokenizador, "is_fast", True):
        return []
    try:
        codificado = _tokenizar(texto, tokenizador, add_special_tokens=False, return_offsets_mapping=True)
    except NotImplementedError:
        return []
    offsets = codificado.get("offset_mapping")
    if not offsets or len(offsets) != len(codificado["input_ids"]):
        return []
    cortes = [0, *(inicio for inicio, _ in offsets[1:]), len(texto)]
    if any(izquierda > derecha for izquierda, derecha in zip(cortes, cortes[1:])):
        return []
    return cortes


def _mayor_corte(maximo: int, cabe: Callable[[int], bool]) -> int:
    """Busca una longitud válida cuando el tokenizador carece de offsets útiles."""
    valido, limite = 0, maximo
    while valido < limite:
        candidato = (valido + limite + 1) // 2
        if cabe(candidato):
            valido = candidato
        else:
            limite = candidato - 1
    return valido


def _ventanas_por_caracteres(
    texto: str, tokenizador: Any, max_secuencia: int, overlap: int,
) -> list[str]:
    fragmentos = []
    inicio = cubierto = 0
    while texto[cubierto:].strip():
        largo = _mayor_corte(
            len(texto) - inicio,
            lambda n: _respeta_limites_de_corte(texto[inicio:inicio + n], tokenizador, max_secuencia),
        )
        fin = inicio + largo
        if fin <= cubierto:
            if inicio < cubierto:
                inicio = cubierto
                continue
            raise ValueError("El tokenizador no permite un corte que respete el límite de secuencia.")
        fragmento = texto[inicio:fin]
        if fragmento.strip():
            fragmentos.append(fragmento)
        cubierto = fin
        inicio = fin
        if overlap:
            inicio -= _mayor_corte(
                largo - 1,
                lambda n: contar_tokens(texto[fin - n:fin], tokenizador) <= overlap,
            )
    return fragmentos


def _ventanas(texto: str, tokenizador: Any, max_secuencia: int, *, overlap: int) -> list[str]:
    if _cabe(texto, tokenizador, max_secuencia):
        return [texto]
    cortes = _cortes_por_token(texto, tokenizador)
    if not cortes:
        return _ventanas_por_caracteres(texto, tokenizador, max_secuencia, overlap)

    fragmentos = []
    inicio = cubierto = 0
    ultimo = len(cortes) - 1
    while cubierto < ultimo:
        for fin in range(min(inicio + MAX_TOKENS_CONTENIDO, ultimo), cubierto, -1):
            if cortes[fin] <= cortes[cubierto]:
                continue
            fragmento = texto[cortes[inicio]:cortes[fin]]
            if _cabe(fragmento, tokenizador, max_secuencia):
                fragmentos.append(fragmento)
                cubierto = fin
                inicio = max(fin - overlap, bisect_right(cortes, cortes[inicio]))
                break
        else:
            if inicio < cubierto:
                inicio = cubierto
                continue
            # Algunos tokens comparten offsets. El respaldo corta el original
            # por caracteres cuando no hay un límite de token utilizable.
            fragmentos.extend(
                _ventanas_por_caracteres(texto[cortes[cubierto]:], tokenizador, max_secuencia, overlap)
            )
            break
    return fragmentos


def segmentar_oraciones(texto: str) -> list[str]:
    """Segmenta mediante puntuación y saltos de línea, con excepciones en español.

    Las abreviaturas conocidas y las iniciales se conservan con el texto siguiente.
    La heurística puede unir oraciones si una abreviatura cierra la frase, dividir
    una abreviatura desconocida o tomar un salto de línea editorial como un límite.
    Los decimales, las fechas y los códigos sin espacios internos se conservan.
    """
    oraciones = []
    inicio = 0
    for limite in _FIN_ORACION.finditer(texto):
        fin = limite.end()
        if limite.group("signo") == "." and not any(salto in limite.group() for salto in "\r\n"):
            fin_punto = limite.end("signo")
            if _ABREVIATURA.search(texto, inicio, fin_punto) or _MARCADOR_LISTA.fullmatch(texto, inicio, fin_punto):
                continue
        oracion = texto[inicio:fin]
        if oracion.strip():
            oraciones.append(oracion)
            inicio = fin
    if texto[inicio:].strip():
        oraciones.append(texto[inicio:])
    return oraciones


def _unidades(texto: str, tokenizador: Any, max_secuencia: int) -> list[tuple[str, bool]]:
    unidades = []
    for oracion in segmentar_oraciones(texto):
        partes = _ventanas(oracion, tokenizador, max_secuencia, overlap=0)
        unidades.extend((parte, len(partes) == 1) for parte in partes)
    return unidades


def chunk_fixed_size(texto: str, *, modelo: Any = None, tokenizador: Any = None) -> list[str]:
    """Aplica ventanas de 120 tokens de contenido con un solapamiento nominal de 16."""
    if not texto.strip():
        return []
    tokenizador, max_secuencia = _configurar(modelo, tokenizador)
    return _ventanas(texto, tokenizador, max_secuencia, overlap=OVERLAP_TOKENS)


def chunk_sentence_aware(texto: str, *, modelo: Any = None, tokenizador: Any = None) -> list[str]:
    """Agrupa hasta cinco oraciones, con una oración entera de solapamiento si cabe."""
    if not texto.strip():
        return []
    tokenizador, max_secuencia = _configurar(modelo, tokenizador)
    unidades = _unidades(texto, tokenizador, max_secuencia)
    fragmentos = []
    inicio = 0
    while inicio < len(unidades):
        fragmento = unidades[inicio][0]
        fin = inicio + 1
        while fin < min(inicio + MAX_ORACIONES, len(unidades)):
            candidato = fragmento + unidades[fin][0]
            if not _cabe(candidato, tokenizador, max_secuencia):
                break
            fragmento = candidato
            fin += 1
        fragmentos.append(fragmento)
        if fin == len(unidades):
            break
        ultima, completa = unidades[fin - 1]
        if completa and fin - 1 > inicio and _cabe(ultima + unidades[fin][0], tokenizador, max_secuencia):
            inicio = fin - 1
        else:
            inicio = fin
    return fragmentos


def _embeddings_normalizados(textos: list[str], modelo: Any) -> np.ndarray:
    vectores = np.asarray(
        modelo.encode(textos, prompt="", convert_to_numpy=True, show_progress_bar=False),
        dtype=np.float64,
    )
    if vectores.shape != (len(textos), DIM_EMBEDDING_TEXTO):
        raise ValueError(f"MiniLM debe devolver un vector de {DIM_EMBEDDING_TEXTO} dimensiones por unidad.")
    normas = np.linalg.norm(vectores, axis=1, keepdims=True)
    if not np.all(np.isfinite(normas)) or np.any(normas == 0):
        raise ValueError("MiniLM devolvió vectores no finitos o de norma cero.")
    return vectores / normas


def _similitud_coseno(izquierda: np.ndarray, derecha: np.ndarray) -> float:
    return float(np.clip(np.dot(izquierda, derecha), -1.0, 1.0))


def chunk_semantic(texto: str, *, modelo: Any = None, tokenizador: Any = None) -> list[str]:
    """Agrupa unidades consecutivas por coseno >= 0.80 y tamaño, sin solapamiento."""
    if not texto.strip():
        return []
    if modelo is None:
        modelo = cargar_modelo_texto()
    tokenizador, max_secuencia = _configurar(modelo, tokenizador)
    unidades = [unidad for unidad, _ in _unidades(texto, tokenizador, max_secuencia)]
    if len(unidades) <= 1:
        return unidades

    vectores = _embeddings_normalizados([unidad.strip() for unidad in unidades], modelo)
    fragmentos = []
    fragmento = unidades[0]
    margen = 2 * math.ulp(UMBRAL_COSENO)  # Incluye la igualdad dentro del redondeo de float64.
    for indice, unidad in enumerate(unidades[1:], start=1):
        similitud = _similitud_coseno(vectores[indice - 1], vectores[indice])
        candidato = fragmento + unidad
        if similitud >= UMBRAL_COSENO - margen and _cabe(candidato, tokenizador, max_secuencia):
            fragmento = candidato
        else:
            fragmentos.append(fragmento)
            fragmento = unidad
    fragmentos.append(fragmento)
    return fragmentos


_ESTRATEGIAS = {
    "fixed_size": chunk_fixed_size,
    "sentence_aware": chunk_sentence_aware,
    "semantic": chunk_semantic,
}


def aplicar_chunking(texto: str, estrategia: str, *, modelo: Any = None, tokenizador: Any = None) -> list[str]:
    """Aplica una de las tres estrategias admitidas por el esquema experimental."""
    funcion = _ESTRATEGIAS[validar_estrategia(estrategia)]
    return funcion(texto, modelo=modelo, tokenizador=tokenizador)
