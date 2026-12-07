"""Genera y persiste embeddings del corpus. Ejecutar con `python -m src.ingesta.vectorizar`.

Esquema de metadata JSONB v1. Ambos tipos incluyen version, modelo,
revision, checkpoint_sha256, dimension, normalizacion y expediente_id.
Texto añade documento_sha256 (contenido SQL UTF-8), fragmento_sha256 (texto
exacto UTF-8), tokens_contenido, tokens_totales, prefijo y chunking (estrategia,
topes y parámetros). Imagen añade arquitectura, pesos, quick_gelu,
modelo_completo, archivo_sha256 (bytes JPEG), ruta_relativa, etiquetas
(lista original ordenada), codigo_foto, evidencia_id y referencias del corpus.
Dispositivo, versiones y tiempos pertenecen exclusivamente al resumen.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import re
import sys
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any
from uuid import UUID

import numpy as np
import psycopg
from PIL import Image
from psycopg.types.json import Jsonb

from src.ingesta.chunking import (
    MAX_ORACIONES,
    MAX_TOKENS_CONTENIDO,
    OVERLAP_TOKENS,
    UMBRAL_COSENO,
    aplicar_chunking,
    contar_tokens,
)
from src.ingesta.embeddings import (
    generar_embeddings_imagen,
    generar_embeddings_texto,
)
from src.modelos import (
    ARCHIVO_CLIP,
    CLIP_QUICK_GELU,
    MODELO_CLIP_ARCH,
    MODELO_CLIP_NOMBRE,
    MODELO_CLIP_PRETRAINED,
    MODELO_EMBEDDING_TEXTO,
    NORMA_ATOL,
    NORMA_RTOL,
    REPO_CLIP,
    REVISION_CLIP,
    REVISION_TEXTO,
    SHA256_CLIP,
    SHA256_TEXTO,
    VECTOR_ATOL,
    VECTOR_RTOL,
    ErrorModelo,
    ModeloCargado,
    cargar_minilm,
    cargar_openclip,
    identificar_modelo_clip,
    inspeccionar_longitud_tokens_texto,
)
from src.rag.db import (
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    ESTRATEGIAS_VALIDAS,
    PROJECT_ROOT,
    get_connection,
    parsear_vector_pg,
)
from src.rag.vectorizar_preguntas import ErrorPreguntas, validar_informe_preguntas

PARAMETROS_CHUNKING = {
    "fixed_size": {"solapamiento_tokens": OVERLAP_TOKENS},
    "sentence_aware": {"max_oraciones": MAX_ORACIONES, "solapamiento_oraciones": 1},
    "semantic": {"umbral_coseno": UMBRAL_COSENO, "solapamiento_oraciones": 0},
}


class ErrorIngesta(ValueError):
    """Fallo con un mensaje apto para el resumen."""


class Discrepancia(ErrorIngesta):
    """Fuentes cambiantes o persistencia incompatible."""


class EjecucionFallida(RuntimeError):
    def __init__(self, resumen: dict[str, Any]):
        self.resumen = resumen
        super().__init__(resumen["error"])


@dataclass(frozen=True)
class Seleccion:
    modo: str
    modalidad: str = "ambos"
    expedientes: tuple[str, ...] = ()
    documentos: tuple[str, ...] = ()
    fotos: tuple[str, ...] = ()

    @property
    def texto(self) -> bool:
        return self.modalidad in ("texto", "ambos")

    @property
    def imagen(self) -> bool:
        return self.modalidad in ("imagenes", "ambos")

    def validar(self) -> None:
        if self.modo not in ("piloto", "completo") or self.modalidad not in ("texto", "imagenes", "ambos"):
            raise ErrorIngesta("Modo o modalidad de ingesta inválidos.")
        if self.modo == "completo":
            if self.expedientes or self.documentos or self.fotos:
                raise ErrorIngesta("El modo completo se ejecuta sin selectores de elementos.")
            return
        for nombre, valores, cantidad in (
            ("expedientes", self.expedientes, 2),
            ("rutas de documentos", self.documentos, 5 if self.texto else 0),
            ("códigos de foto", self.fotos, 5 if self.imagen else 0),
        ):
            if len(valores) != cantidad or len(set(valores)) != cantidad or any(not v.strip() for v in valores):
                raise ErrorIngesta(f"El piloto requiere exactamente {cantidad} {nombre} distintos.")


@dataclass(frozen=True)
class Documento:
    id: UUID
    expediente_directo_id: UUID | None
    peritaje_id: UUID | None
    titulo: str
    tipo_documento: str
    idioma: str
    fecha_documento: datetime
    ruta_archivo: str | None
    contenido_texto: str
    expediente_id: UUID
    radicado: str

    @property
    def referencia(self) -> str:
        return self.ruta_archivo or str(self.id)


@dataclass(frozen=True)
class Fotografia:
    id: UUID
    evidencia_id: UUID
    peritaje_id: UUID | None
    codigo_foto: str
    tipo_encuadre: str
    descripcion_tecnica: str | None
    url_almacenamiento: str
    fecha_captura: datetime
    expediente_id: UUID
    radicado: str
    evidencia_rotulo: str
    numero_dictamen: str | None


@dataclass(frozen=True)
class Fuentes:
    expedientes: tuple[tuple[UUID, str], ...]
    documentos: tuple[Documento, ...]
    fotos: tuple[Fotografia, ...]


@dataclass(frozen=True)
class ImagenFuente:
    sha256: str
    metadata: dict[str, Any]
    copia: Path | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Fragmento:
    documento: Documento
    estrategia: str
    indice: int
    texto: str
    metadata: dict[str, Any]

    @property
    def clave(self) -> tuple[UUID, str, int]:
        return self.documento.id, self.estrategia, self.indice

    @property
    def referencia(self) -> str:
        return f"Documento {self.documento.referencia}, {self.estrategia}, fragmento {self.indice}"


@dataclass(frozen=True)
class VectorImagen:
    fotografia: Fotografia
    identificador: str
    metadata: dict[str, Any]
    vector: np.ndarray


def _filas(cur: Any, consulta: str, parametros: tuple[Any, ...] = ()) -> list[tuple]:
    cur.execute(consulta, parametros)
    return cur.fetchall()


def _elegir(filas: Iterable, claves: tuple[str, ...], atributo: str, descripcion: str) -> list:
    requeridas = set(claves)
    elegidas = [fila for fila in filas if getattr(fila, atributo) in requeridas]
    encontradas = {getattr(fila, atributo) for fila in elegidas}
    if encontradas != requeridas or len(elegidas) != len(claves):
        faltantes = ", ".join(sorted(requeridas - encontradas))
        raise ErrorIngesta(f"{descripcion}: selección faltante o ambigua ({faltantes or 'duplicados'}).")
    return elegidas


def leer_fuentes(cur: Any, seleccion: Seleccion) -> Fuentes:
    """Lee una selección SQL coherente dentro de la transacción del llamador."""
    radicados = list(seleccion.expedientes) if seleccion.modo == "piloto" else None
    filtro = (radicados, radicados)
    expedientes = _filas(cur, """
        SELECT id, codigo_radicado FROM expedientes_judiciales
        WHERE (%s::text[] IS NULL OR codigo_radicado = ANY(%s::text[]))
        ORDER BY codigo_radicado, id
    """, filtro)
    if radicados is not None and {fila[1] for fila in expedientes} != set(radicados):
        raise ErrorIngesta("Faltan radicados del piloto en expedientes_judiciales.")

    documentos = []
    if seleccion.texto:
        documentos = [Documento(*fila) for fila in _filas(cur, """
            SELECT d.id, d.expediente_id, d.peritaje_id, d.titulo, d.tipo_documento,
                   d.idioma, d.fecha_documento, d.ruta_archivo, d.contenido_texto,
                   e.id, e.codigo_radicado
            FROM documentos_forenses d
            LEFT JOIN peritajes p ON p.id = d.peritaje_id
            LEFT JOIN expedientes_judiciales e ON e.id = COALESCE(d.expediente_id, p.expediente_id)
            WHERE (%s::text[] IS NULL OR e.codigo_radicado = ANY(%s::text[]))
            ORDER BY e.codigo_radicado, d.ruta_archivo, d.id
        """, filtro)]
        if radicados is not None:
            documentos = _elegir(documentos, seleccion.documentos, "ruta_archivo", "Documentos del piloto")
        for doc in documentos:
            xor = (doc.expediente_directo_id is None) != (doc.peritaje_id is None)
            if not xor or doc.expediente_id is None or doc.expediente_directo_id not in (None, doc.expediente_id):
                raise ErrorIngesta(f"Documento {doc.referencia}: origen relacional inválido.")
            if not doc.contenido_texto.strip():
                raise ErrorIngesta(f"Documento {doc.referencia}: contenido SQL vacío.")

    fotos = []
    if seleccion.imagen:
        fotos = [Fotografia(*fila) for fila in _filas(cur, """
            SELECT f.id, f.evidencia_id, f.peritaje_id, f.codigo_foto, f.tipo_encuadre,
                   f.descripcion_tecnica, f.url_almacenamiento, f.fecha_captura,
                   e.id, e.codigo_radicado, ev.codigo_rotulo, p.numero_dictamen
            FROM fotografias_evidencia f
            JOIN evidencias ev ON ev.id = f.evidencia_id
            JOIN expedientes_judiciales e ON e.id = ev.expediente_id
            LEFT JOIN peritajes p ON p.id = f.peritaje_id
            WHERE (%s::text[] IS NULL OR e.codigo_radicado = ANY(%s::text[]))
            ORDER BY e.codigo_radicado, f.codigo_foto, f.id
        """, filtro)]
        if len({foto.codigo_foto for foto in fotos}) != len(fotos):
            raise ErrorIngesta("Hay códigos de fotografía duplicados en SQL.")
        if radicados is not None:
            fotos = _elegir(fotos, seleccion.fotos, "codigo_foto", "Fotografías del piloto")

    for activo, filas, cantidad, nombre in (
        (seleccion.texto, documentos, 40, "documentos"),
        (seleccion.imagen, fotos, 60, "fotografías"),
    ):
        if not activo:
            continue
        esperado = 5 if radicados is not None else cantidad
        if len(filas) != esperado or len({fila.id for fila in filas}) != esperado:
            raise ErrorIngesta(f"Cobertura de {nombre} inválida: se esperaban {esperado}, llegaron {len(filas)}.")
        if radicados is not None and {fila.radicado for fila in filas} != set(radicados):
            raise ErrorIngesta(f"Los {nombre} del piloto deben cubrir ambos expedientes.")
    return Fuentes(tuple(expedientes), tuple(documentos), tuple(fotos))


def _ruta_jpeg(raiz: Path, parte: str, valor: str, codigo: str) -> Path:
    relativa = PurePosixPath(valor)
    if (
        len(relativa.parts) != 4 or relativa.parts[:3] != ("data", parte, "imagenes")
        or relativa.as_posix() != valor or relativa.suffix.lower() not in (".jpg", ".jpeg")
        or "\\" in valor or ":" in valor
    ):
        raise ErrorIngesta(f"Fotografía {codigo}: ruta JPEG relativa inválida.")
    carpeta = raiz / "data" / parte / "imagenes"
    ruta = (raiz / relativa).resolve()
    if not ruta.is_relative_to(carpeta):
        raise ErrorIngesta(f"Fotografía {codigo}: ruta fuera del directorio autorizado.")
    return ruta


def _catalogo_imagenes(raiz: Path, seleccion: set[str] | None) -> dict[str, tuple[Path, dict]]:
    catalogo = {}
    rutas = set()
    for parte in ("parte1", "parte2"):
        carpeta = raiz / "data" / parte
        archivo = carpeta / "imagenes_meta.json"
        try:
            if not archivo.resolve().is_relative_to(carpeta):
                raise ErrorIngesta(f"{parte}: JSON fuera del directorio autorizado.")
            entradas = json.loads(archivo.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ErrorIngesta(f"{parte}: no se pudo leer imagenes_meta.json.") from exc
        if not isinstance(entradas, list):
            raise ErrorIngesta(f"{parte}: imagenes_meta.json debe contener una lista.")
        for entrada in entradas:
            codigo = entrada.get("codigo_foto") if isinstance(entrada, dict) else None
            if seleccion is not None and (not isinstance(codigo, str) or codigo not in seleccion):
                continue
            if not isinstance(codigo, str) or not codigo.strip():
                raise ErrorIngesta(f"{parte}: entrada sin codigo_foto válido.")
            if codigo in catalogo:
                raise ErrorIngesta(f"Fotografía {codigo}: código duplicado en los metadatos.")
            etiquetas = entrada.get("etiquetas")
            if not isinstance(etiquetas, list) or any(not isinstance(e, str) or not e.strip() for e in etiquetas):
                raise ErrorIngesta(f"Fotografía {codigo}: etiquetas debe ser una lista de cadenas no vacías.")
            valor = entrada.get("url_almacenamiento")
            if not isinstance(valor, str):
                raise ErrorIngesta(f"Fotografía {codigo}: falta la ruta JPEG del catálogo.")
            ruta = _ruta_jpeg(raiz, parte, valor, codigo)
            if ruta in rutas:
                raise ErrorIngesta(f"Fotografía {codigo}: ruta JPEG compartida por códigos diferentes.")
            rutas.add(ruta)
            catalogo[codigo] = (ruta, entrada)
    return catalogo


def validar_imagenes(
    raiz: Path, fuentes: Fuentes, *, completo: bool, copias: ExitStack | None = None,
) -> dict[UUID, ImagenFuente]:
    """Cruza el catálogo por código y prepara una copia de los bytes validados."""
    if not fuentes.fotos:
        return {}
    raiz = raiz.resolve()
    codigos = {foto.codigo_foto for foto in fuentes.fotos}
    catalogo = _catalogo_imagenes(raiz, None if completo else codigos)
    faltantes = codigos - catalogo.keys()
    sobrantes = catalogo.keys() - codigos if completo else set()
    if faltantes or sobrantes:
        raise ErrorIngesta(
            f"Catálogo fotográfico incompleto: faltan en JSON {sorted(faltantes)}, "
            f"faltan en SQL {sorted(sobrantes)}."
        )
    imagenes = {}
    for foto in fuentes.fotos:
        ruta, entrada = catalogo[foto.codigo_foto]
        comparables = {
            "url_almacenamiento": foto.url_almacenamiento,
            "evidencia_rotulo": foto.evidencia_rotulo,
            "numero_dictamen_ref": foto.numero_dictamen,
            "tipo_encuadre": foto.tipo_encuadre,
            "descripcion_tecnica": foto.descripcion_tecnica,
            "codigo_radicado": foto.radicado,
        }
        diferentes = [
            campo for campo, esperado in comparables.items()
            if (campo != "codigo_radicado" or campo in entrada)
            and (entrada.get(campo) != esperado or campo == "numero_dictamen_ref" and campo not in entrada)
        ]
        try:
            fecha = datetime.fromisoformat(entrada["fecha_captura"])
        except (KeyError, TypeError, ValueError):
            fecha = None
        if fecha != foto.fecha_captura:
            diferentes.append("fecha_captura")
        if diferentes:
            raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: SQL y JSON difieren en {', '.join(diferentes)}.")

        referencias = {}
        for campo in ("id_img_ref", "id_doc_ref", "origen"):
            if campo in entrada:
                valor = entrada[campo]
                if not isinstance(valor, str) or not valor.strip():
                    raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: referencia {campo} inválida.")
                referencias[campo] = valor
        if referencias.get("id_img_ref", ruta.stem) != ruta.stem:
            raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: id_img_ref no corresponde al JPEG.")
        if "id_doc_ref" in referencias:
            id_doc = referencias["id_doc_ref"]
            carpeta_docs = raiz / "data" / PurePosixPath(foto.url_almacenamiento).parts[1] / "documentos"
            if not re.fullmatch(r"doc_[0-9]+", id_doc):
                raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: id_doc_ref inválido.")
            ruta_doc = (carpeta_docs / f"{id_doc}.txt").resolve()
            if not ruta_doc.is_relative_to(carpeta_docs) or not ruta_doc.is_file():
                raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: id_doc_ref no corresponde a un documento del corpus.")
        if not ruta.is_file():
            raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: JPEG inexistente o ilegible.")
        try:
            contenido = ruta.read_bytes()
            with Image.open(io.BytesIO(contenido)) as imagen:
                if imagen.format != "JPEG":
                    raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: el archivo no tiene formato JPEG.")
                imagen.load()
        except ErrorIngesta:
            raise
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: JPEG inexistente o ilegible.") from exc
        copia = None
        if copias is not None:
            with NamedTemporaryFile(prefix="vectorizar-", suffix=".jpg", delete=False) as temporal:
                copia = Path(temporal.name)
                copias.callback(copia.unlink, missing_ok=True)
                temporal.write(contenido)
        imagenes[foto.id] = ImagenFuente(hashlib.sha256(contenido).hexdigest(), {
            "ruta_relativa": foto.url_almacenamiento,
            "etiquetas": entrada["etiquetas"],
            "codigo_foto": foto.codigo_foto,
            "expediente_id": str(foto.expediente_id),
            "codigo_radicado": foto.radicado,
            "evidencia_id": str(foto.evidencia_id),
            "evidencia_rotulo": foto.evidencia_rotulo,
            "numero_dictamen_ref": foto.numero_dictamen,
            **referencias,
        }, copia)
    return imagenes


def _sha256_texto(texto: str) -> str:
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def identificador_clip_sql(revision: str) -> str:
    identificador = identificar_modelo_clip(revision)
    if len(identificador) <= 80:
        return identificador
    # Formato reversible reservado a ViT-B-32/openai/QuickGELU. Conserva los
    # 256 bits y usa un espacio de nombres distinto del identificador por commit.
    digest = bytes.fromhex(revision.removeprefix("sha256:"))
    compacto = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return f"oc:ViT-B-32:openai:quickgelu@sha256:{compacto}"


def _metadata_modelo(cargado: ModeloCargado, modelo: str, dimension: int) -> dict[str, Any]:
    return {
        "version": 1, "modelo": modelo, "revision": cargado.revision,
        "checkpoint_sha256": cargado.sha256, "dimension": dimension, "normalizacion": "L2",
    }


def _tokens(modelo: Any, texto: str, referencia: str) -> tuple[int, int]:
    if not isinstance(texto, str) or not texto.strip():
        raise ErrorIngesta(f"{referencia}: fragmento vacío.")
    contenido = contar_tokens(texto, modelo.tokenizer)
    total, limite = inspeccionar_longitud_tokens_texto(modelo, texto)
    limpio = texto.strip()
    contenido_limpio = contar_tokens(limpio, modelo.tokenizer)
    total_limpio = inspeccionar_longitud_tokens_texto(modelo, limpio)[0]
    if (
        min(contenido, contenido_limpio) <= 0
        or max(contenido, contenido_limpio) > MAX_TOKENS_CONTENIDO
        or max(total, total_limpio) > limite
    ):
        raise ErrorIngesta(f"{referencia}: fragmento fuera del límite real de tokens.")
    return contenido, total


def preparar_fragmentos(documentos: tuple[Documento, ...], cargado: ModeloCargado) -> list[Fragmento]:
    fragmentos = []
    base = _metadata_modelo(cargado, MODELO_EMBEDDING_TEXTO, DIM_EMBEDDING_TEXTO)
    for doc in documentos:
        documento_sha256 = _sha256_texto(doc.contenido_texto)
        for estrategia in ESTRATEGIAS_VALIDAS:
            contexto = f"Documento {doc.referencia}, {estrategia}"
            try:
                textos = aplicar_chunking(doc.contenido_texto, estrategia, modelo=cargado.modelo)
            except (TypeError, ValueError) as exc:
                raise ErrorIngesta(f"{contexto}: falló la fragmentación.") from exc
            if not textos:
                raise ErrorIngesta(f"{contexto}: no se generaron fragmentos.")
            config = {
                "estrategia": estrategia,
                "max_tokens_contenido": MAX_TOKENS_CONTENIDO,
                "max_tokens_totales": int(cargado.modelo.max_seq_length),
                **PARAMETROS_CHUNKING[estrategia],
            }
            for indice, texto in enumerate(textos):
                contenido, total = _tokens(cargado.modelo, texto, f"{contexto}, fragmento {indice}")
                fragmentos.append(Fragmento(doc, estrategia, indice, texto, {
                    **base, "documento_sha256": documento_sha256, "fragmento_sha256": _sha256_texto(texto),
                    "tokens_contenido": contenido, "tokens_totales": total, "chunking": config,
                    "expediente_id": str(doc.expediente_id), "prefijo": "",
                }))
    return fragmentos


def _vectores_validos(salida: Any, referencias: list[str], dimension: int) -> np.ndarray:
    vectores = np.asarray(salida, dtype=np.float32)
    if vectores.shape != (len(referencias), dimension):
        raise ErrorIngesta(f"Lote desde {referencias[0]}: forma vectorial {vectores.shape} inválida.")
    for referencia, vector in zip(referencias, vectores, strict=True):
        if not np.isfinite(vector).all() or not np.isclose(
            np.linalg.norm(vector), 1, rtol=NORMA_RTOL, atol=NORMA_ATOL,
        ):
            raise ErrorIngesta(f"{referencia}: vector no finito o de norma L2 inválida.")
    return vectores


def vectorizar_fragmentos(
    fragmentos: list[Fragmento], cargado: ModeloCargado, lote: int, dispositivo: str,
) -> np.ndarray:
    resultado = np.empty((len(fragmentos), DIM_EMBEDDING_TEXTO), dtype=np.float32)
    for inicio in range(0, len(fragmentos), lote):
        grupo = fragmentos[inicio:inicio + lote]
        try:
            vectores = generar_embeddings_texto(
                [f.texto for f in grupo], lote, modelo=cargado.modelo, dispositivo=dispositivo,
            )
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ErrorIngesta(f"Lote desde {grupo[0].referencia}: falló la vectorización.") from exc
        resultado[inicio:inicio + len(grupo)] = _vectores_validos(
            vectores, [f.referencia for f in grupo], DIM_EMBEDDING_TEXTO,
        )
    return resultado


def vectorizar_fotos(
    fotos: tuple[Fotografia, ...], imagenes: dict[UUID, ImagenFuente],
    cargado: ModeloCargado, lote: int, dispositivo: str,
) -> list[VectorImagen]:
    identificador = identificador_clip_sql(cargado.revision)
    base = {
        **_metadata_modelo(cargado, MODELO_CLIP_NOMBRE, DIM_EMBEDDING_CLIP),
        "arquitectura": MODELO_CLIP_ARCH, "pesos": MODELO_CLIP_PRETRAINED,
        "quick_gelu": CLIP_QUICK_GELU, "modelo_completo": identificar_modelo_clip(cargado.revision),
        "preprocesamiento": "open_clip_evaluacion_rgb_exif",
    }
    registros = []
    for inicio in range(0, len(fotos), lote):
        grupo = fotos[inicio:inicio + lote]
        rutas = []
        for foto in grupo:
            copia = imagenes[foto.id].copia
            if copia is None:
                raise ErrorIngesta(f"Fotografía {foto.codigo_foto}: falta la copia de los bytes validados.")
            rutas.append(copia)
        try:
            salida = generar_embeddings_imagen(
                rutas, lote, modelo=cargado.modelo,
                preprocesador=cargado.preprocesador, dispositivo=dispositivo,
            )
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            raise ErrorIngesta(f"Lote desde fotografía {grupo[0].codigo_foto}: falló la vectorización.") from exc
        referencias = [f"Fotografía {foto.codigo_foto}" for foto in grupo]
        vectores = _vectores_validos(salida, referencias, DIM_EMBEDDING_CLIP)
        for foto, vector in zip(grupo, vectores, strict=True):
            imagen = imagenes[foto.id]
            metadata = {**base, **imagen.metadata, "archivo_sha256": imagen.sha256}
            registros.append(VectorImagen(foto, identificador, metadata, vector))
    return registros


def validar_cobertura(
    fuentes: Fuentes, fragmentos: list[Fragmento], fotos: list[VectorImagen],
) -> None:
    esperados = {(doc.id, estrategia) for doc in fuentes.documentos for estrategia in ESTRATEGIAS_VALIDAS}
    indices: dict[tuple[UUID, str], list[int]] = {}
    for fragmento in fragmentos:
        indices.setdefault(fragmento.clave[:2], []).append(fragmento.indice)
    if indices.keys() != esperados:
        faltantes = sorted((str(doc), est) for doc, est in esperados - indices.keys())
        extras = sorted((str(doc), est) for doc, est in indices.keys() - esperados)
        raise ErrorIngesta(f"Cobertura textual incompleta: faltan {faltantes}, sobran {extras}.")
    for clave, valores in indices.items():
        if valores != list(range(len(valores))):
            raise ErrorIngesta(f"Documento {clave[0]}, {clave[1]}: índices no consecutivos desde cero.")
    presentes = {registro.fotografia.id for registro in fotos}
    if presentes != {foto.id for foto in fuentes.fotos} or len(presentes) != len(fotos):
        raise ErrorIngesta("Cobertura visual incompleta o duplicada.")


def _validar_vector_existente(
    actual: Any, esperado: np.ndarray, dimension: int, referencia: str,
) -> None:
    try:
        vector = parsear_vector_pg(actual, dimension)
        _vectores_validos(vector[None, :], [referencia], dimension)
    except (TypeError, ValueError) as exc:
        raise Discrepancia(f"{referencia}: el vector almacenado incumple dimensión, finitud o norma L2.") from exc
    if not np.allclose(vector, esperado, rtol=VECTOR_RTOL, atol=VECTOR_ATOL):
        raise Discrepancia(f"{referencia}: el vector almacenado difiere fuera de tolerancia.")


def _comparar_metadata(actual: Any, esperado: dict[str, Any], referencia: str) -> None:
    def canonico(valor: Any) -> str:
        return json.dumps(valor, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    if isinstance(actual, dict):
        diferentes = sorted(
            campo for campo in actual.keys() | esperado.keys()
            if campo not in actual or campo not in esperado or canonico(actual[campo]) != canonico(esperado[campo])
        )
        if not diferentes:
            return
        # Enumerar solo claves del esquema conocido, sin volcar contenido almacenado.
        campos = [c for c in diferentes if c in esperado]
        if actual.keys() - esperado.keys():
            campos.append("claves adicionales")
        raise Discrepancia(f"{referencia}: metadata incompatible en {', '.join(campos)}.")
    raise Discrepancia(f"{referencia}: metadata almacenada inválida.")


def _leer_texto(
    cur: Any, fuentes: Fuentes, deseados: dict[tuple[UUID, str, int], tuple[Fragmento, np.ndarray]],
) -> dict[tuple[UUID, str, int], UUID]:
    if not deseados:
        return {}
    verificados = {}
    nombres = {doc.id: doc.referencia for doc in fuentes.documentos}
    filas = _filas(cur, """
        SELECT id, documento_id, estrategia_chunking, chunk_index, chunk_texto,
               modelo_vectorizador, metadata, embedding
        FROM embeddings_texto WHERE documento_id = ANY(%s::uuid[])
        ORDER BY documento_id, estrategia_chunking, chunk_index
    """, (list(nombres),))
    for id_registro, doc, estrategia, indice, texto, modelo, metadata, vector in filas:
        clave = doc, estrategia, indice
        referencia = f"Documento {nombres[doc]}, {estrategia}, fragmento {indice}"
        if clave not in deseados or clave in verificados:
            raise Discrepancia(f"{referencia}: fragmento sobrante o duplicado.")
        fragmento, esperado = deseados[clave]
        if texto != fragmento.texto or modelo != MODELO_EMBEDDING_TEXTO:
            raise Discrepancia(f"{referencia}: texto o modelo almacenado incompatible.")
        _comparar_metadata(metadata, fragmento.metadata, referencia)
        _validar_vector_existente(vector, esperado, DIM_EMBEDDING_TEXTO, referencia)
        verificados[clave] = id_registro
    return verificados


def _leer_imagenes(cur: Any, deseadas: dict[UUID, VectorImagen]) -> dict[UUID, UUID]:
    if not deseadas:
        return {}
    verificados = {}
    filas = _filas(cur, """
        SELECT id, fotografia_id, modelo_vectorizador, metadata, embedding
        FROM embeddings_imagen WHERE fotografia_id = ANY(%s::uuid[])
        ORDER BY fotografia_id, modelo_vectorizador
    """, (list(deseadas),))
    for id_registro, id_foto, modelo, metadata, vector in filas:
        registro = deseadas[id_foto]
        referencia = f"Fotografía {registro.fotografia.codigo_foto}"
        if modelo != registro.identificador or id_foto in verificados:
            raise Discrepancia(f"{referencia}: representación visual sobrante, duplicada o de otro modelo.")
        _comparar_metadata(metadata, registro.metadata, referencia)
        _validar_vector_existente(vector, registro.vector, DIM_EMBEDDING_CLIP, referencia)
        verificados[id_foto] = id_registro
    return verificados


def _verificar_persistencia(esperados: dict, previos: dict, comprobados: dict, contexto: str) -> None:
    faltantes = esperados.keys() - comprobados.keys()
    if faltantes:
        raise Discrepancia(f"{contexto}: faltan registros tras la escritura {sorted(map(str, faltantes))}.")
    cambiados = [clave for clave, id_previo in previos.items() if comprobados[clave] != id_previo]
    if cambiados:
        raise Discrepancia(f"{contexto}: cambiaron UUID existentes {list(map(str, cambiados))}.")


def persistir(
    cur: Any, fuentes: Fuentes, fragmentos: list[Fragmento], vectores: np.ndarray, fotos: list[VectorImagen],
) -> dict[str, dict[str, int]]:
    """Reconcilia e inserta bajo los bloqueos de escritura de la transacción."""
    texto = {f.clave: (f, vector) for f, vector in zip(fragmentos, vectores, strict=True)}
    imagen = {f.fotografia.id: f for f in fotos}
    texto_previo = _leer_texto(cur, fuentes, texto)
    imagen_previa = _leer_imagenes(cur, imagen)

    nuevo_texto = [
        (*clave, f.texto, Jsonb(f.metadata), vector, MODELO_EMBEDDING_TEXTO)
        for clave, (f, vector) in texto.items() if clave not in texto_previo
    ]
    nuevas_imagenes = [
        (id_foto, f.identificador, Jsonb(f.metadata), f.vector)
        for id_foto, f in imagen.items() if id_foto not in imagen_previa
    ]
    # Los ndarray float32 se adaptan como vector por get_connection/pgvector.
    if nuevo_texto:
        cur.executemany("""
            INSERT INTO embeddings_texto
                (documento_id, estrategia_chunking, chunk_index, chunk_texto, metadata, embedding, modelo_vectorizador)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, nuevo_texto)
    if nuevas_imagenes:
        cur.executemany("""
            INSERT INTO embeddings_imagen (fotografia_id, modelo_vectorizador, metadata, embedding)
            VALUES (%s, %s, %s, %s)
        """, nuevas_imagenes)

    _verificar_persistencia(texto, texto_previo, _leer_texto(cur, fuentes, texto) if nuevo_texto else texto_previo, "Texto")
    _verificar_persistencia(imagen, imagen_previa, _leer_imagenes(cur, imagen) if nuevas_imagenes else imagen_previa, "Imagen")
    return {
        "texto": {"insertados": len(nuevo_texto), "compatibles": len(texto_previo)},
        "imagenes": {"insertados": len(nuevas_imagenes), "compatibles": len(imagen_previa)},
    }


def _bloquear(cur: Any, seleccion: Seleccion) -> None:
    fuentes = {"expedientes_judiciales", "peritajes"}
    destinos = []
    if seleccion.texto:
        fuentes.add("documentos_forenses")
        destinos.append("embeddings_texto")
    if seleccion.imagen:
        fuentes.update(("evidencias", "fotografias_evidencia"))
        destinos.append("embeddings_imagen")
    # Nombres internos fijos. SHARE estabiliza las fuentes y SHARE ROW
    # EXCLUSIVE serializa los escritores, incluso si no usan este módulo.
    cur.execute(f"LOCK TABLE {', '.join(sorted(fuentes))} IN SHARE MODE")
    cur.execute(f"LOCK TABLE {', '.join(sorted(destinos))} IN SHARE ROW EXCLUSIVE MODE")


def _revalidar_fuentes(
    cur: Any, seleccion: Seleccion, raiz: Path, originales: Fuentes, imagenes: dict[UUID, ImagenFuente],
) -> None:
    try:
        actuales = leer_fuentes(cur, seleccion)
        fotos_actuales = validar_imagenes(raiz, actuales, completo=seleccion.modo == "completo")
    except ErrorIngesta as exc:
        raise Discrepancia(f"Las fuentes cambiaron durante la vectorización. {exc}") from exc
    for antes, despues in ((originales.documentos, actuales.documentos), (originales.fotos, actuales.fotos)):
        previos = {fila.id: fila for fila in antes}
        vigentes = {fila.id: fila for fila in despues}
        cambios = [previos.get(id_fila) or vigentes[id_fila] for id_fila in previos.keys() | vigentes.keys()
                   if previos.get(id_fila) != vigentes.get(id_fila)]
        if cambios:
            nombres = sorted(f.referencia if isinstance(f, Documento) else f.codigo_foto for f in cambios)
            raise Discrepancia(f"Las fuentes SQL cambiaron durante la vectorización: {nombres}.")
    if originales.expedientes != actuales.expedientes:
        raise Discrepancia("Los expedientes de la selección cambiaron durante la vectorización.")
    distintas = [f.codigo_foto for f in actuales.fotos if imagenes[f.id] != fotos_actuales[f.id]]
    if distintas:
        raise Discrepancia(f"Cambiaron los JPEG o sus metadatos durante la vectorización: {distintas}.")


@contextmanager
def _medir(resumen: dict[str, Any], fase: str):
    inicio = perf_counter()
    try:
        yield
    finally:
        resumen["tiempos_segundos"][fase] = round(perf_counter() - inicio, 6)


def _versiones() -> dict[str, str | None]:
    paquetes = (
        "psycopg", "pgvector", "numpy", "Pillow", "torch", "torchvision",
        "sentence-transformers", "transformers", "huggingface-hub", "open-clip-torch",
    )
    versiones = {"python": sys.version.split()[0]}
    for paquete in paquetes:
        try:
            versiones[paquete] = version(paquete)
        except PackageNotFoundError:
            versiones[paquete] = None
    return versiones


def _registrar_fragmentos(resumen: dict[str, Any], fragmentos: list[Fragmento]) -> None:
    for estrategia in ESTRATEGIAS_VALIDAS:
        grupo = [f for f in fragmentos if f.estrategia == estrategia]
        resumen["fragmentos_por_estrategia"][estrategia] = len(grupo)
        resumen["documentos_por_estrategia"][estrategia] = len({f.documento.id for f in grupo})
        if grupo:
            resumen["tokens"][estrategia] = {}
            for campo in ("tokens_contenido", "tokens_totales"):
                tokens = [f.metadata[campo] for f in grupo]
                resumen["tokens"][estrategia][campo] = {
                    "min": min(tokens), "max": max(tokens), "total": sum(tokens),
                    "promedio": round(sum(tokens) / len(tokens), 3),
                }


def _validar_modelo(cargado: ModeloCargado, revision: str, sha256: str, nombre: str) -> None:
    if (cargado.revision, cargado.sha256) != (revision, sha256):
        raise ErrorIngesta(f"{nombre}: revisión efectiva o hash del checkpoint sin verificar.")


def _mensaje_error(exc: Exception | KeyboardInterrupt, fase: str) -> str:
    if isinstance(exc, (ErrorIngesta, ErrorModelo, ErrorPreguntas)):
        return str(exc)
    if isinstance(exc, psycopg.Error):
        estado = f", SQLSTATE {exc.sqlstate}" if exc.sqlstate else ""
        return f"Error de PostgreSQL en {fase} ({type(exc).__name__}{estado})."
    # Excepciones de bibliotecas externas pueden contener URLs o credenciales.
    return f"Error en {fase} ({type(exc).__name__})."


def ejecutar_pipeline(
    seleccion: Seleccion, *, apply: bool = False, inventario: bool = False,
    lote_texto: int = 32, lote_imagen: int = 8, dispositivo: str = "cpu",
    revision_preguntas_texto: str | None = None, revision_preguntas_clip: str | None = None,
    informe_preguntas: Path | None = None,
    raiz: Path = PROJECT_ROOT, conectar: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta lectura, generación y persistencia. Los errores llevan un resumen."""
    conectar = conectar or get_connection
    resumen: dict[str, Any] = {
        "modo": seleccion.modo, "modalidad": seleccion.modalidad,
        "ejecucion": "inventario" if inventario else "apply" if apply else "prueba",
        "inicio_utc": datetime.now(timezone.utc).isoformat(),
        "resultado": "ROLLBACK", "transaccion_persistencia_iniciada": False,
        "expedientes": [], "documentos_seleccionados": [], "fotografias_seleccionadas": [],
        "documentos_procesados": 0, "fotografias_procesadas": 0,
        "fragmentos_por_estrategia": dict.fromkeys(ESTRATEGIAS_VALIDAS, 0),
        "documentos_por_estrategia": dict.fromkeys(ESTRATEGIAS_VALIDAS, 0),
        "tokens": {}, "modelos": {}, "discrepancias": [],
        "tiempos_segundos": dict.fromkeys(("fuentes", "carga_modelos", "chunking", "vectorizacion", "persistencia")),
        "registros": {tipo: {"insertados": 0, "compatibles": 0} for tipo in ("texto", "imagenes")},
        "insertados_almacenados": 0, "dispositivo": None, "dependencias": _versiones(),
    }
    fase = "validación de argumentos"
    commit_en_curso = False
    try:
        seleccion.validar()
        if inventario and apply:
            raise ErrorIngesta("--inventario y --apply son incompatibles.")
        if dispositivo not in ("cpu", "cuda") or any(type(n) is not int or n < 1 for n in (lote_texto, lote_imagen)):
            raise ErrorIngesta("Dispositivo o tamaño de lote inválido.")
        for activo, recibido, esperado, argumento in (
            (seleccion.texto, revision_preguntas_texto, REVISION_TEXTO, "--revision-preguntas-texto"),
            (seleccion.imagen, revision_preguntas_clip, REVISION_CLIP, "--revision-preguntas-clip"),
        ):
            if activo and recibido is not None and recibido != esperado:
                raise ErrorIngesta(f"{argumento} difiere del contrato de modelos.")
        informe = None
        if apply:
            if informe_preguntas is None:
                raise ErrorIngesta("--apply requiere --informe-preguntas con evidencia de compatibilidad.")
            try:
                contenido = Path(informe_preguntas).read_bytes()
                informe = json.loads(contenido)
                if not isinstance(informe, dict):
                    raise ValueError("El informe debe ser un objeto JSON.")
            except (OSError, ValueError) as exc:
                raise ErrorIngesta("No se pudo leer el informe JSON de preguntas.") from exc
            resumen["informe_preguntas_sha256"] = hashlib.sha256(contenido).hexdigest()

        fase = "lectura y validación de fuentes"
        with ExitStack() as copias:
            with _medir(resumen, "fuentes"):
                with closing(conectar(autocommit=True)) as conn, conn.transaction(force_rollback=True), conn.cursor() as cur:
                    cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
                    fuentes = leer_fuentes(cur, seleccion)
                resumen["expedientes"] = [{"id": str(id_exp), "radicado": codigo} for id_exp, codigo in fuentes.expedientes]
                resumen["documentos_seleccionados"] = [
                    {"id": str(d.id), "radicado": d.radicado, "ruta": d.ruta_archivo, "titulo": d.titulo}
                    for d in fuentes.documentos
                ]
                resumen["fotografias_seleccionadas"] = [
                    {"id": str(f.id), "radicado": f.radicado, "codigo_foto": f.codigo_foto}
                    for f in fuentes.fotos
                ]
                imagenes = validar_imagenes(
                    raiz, fuentes, completo=seleccion.modo == "completo", copias=None if inventario else copias,
                )
            if inventario:
                return resumen

            fase = "carga de modelos"
            resumen["dispositivo"] = dispositivo
            with _medir(resumen, "carga_modelos"):
                texto = cargar_minilm(dispositivo) if seleccion.texto else None
                if texto is not None:
                    _validar_modelo(texto, REVISION_TEXTO, SHA256_TEXTO, "MiniLM")
                    resumen["modelos"]["texto"] = _metadata_modelo(texto, MODELO_EMBEDDING_TEXTO, DIM_EMBEDDING_TEXTO)
                clip = cargar_openclip(dispositivo) if seleccion.imagen else None
                if clip is not None:
                    _validar_modelo(clip, REVISION_CLIP, SHA256_CLIP, "OpenCLIP")
                    resumen["modelos"]["imagenes"] = _metadata_modelo(
                        clip, identificar_modelo_clip(clip.revision), DIM_EMBEDDING_CLIP,
                    )

            fase = "chunking"
            with _medir(resumen, "chunking"):
                fragmentos = preparar_fragmentos(fuentes.documentos, texto) if texto is not None else []
                _registrar_fragmentos(resumen, fragmentos)

            fase = "vectorización"
            with _medir(resumen, "vectorizacion"):
                vectores = (
                    vectorizar_fragmentos(fragmentos, texto, lote_texto, dispositivo)
                    if texto is not None else np.empty((0, DIM_EMBEDDING_TEXTO), dtype=np.float32)
                )
                resumen["documentos_procesados"] = len(fuentes.documentos)
                fotos = vectorizar_fotos(fuentes.fotos, imagenes, clip, lote_imagen, dispositivo) if clip is not None else []
                resumen["fotografias_procesadas"] = len(fotos)
                validar_cobertura(fuentes, fragmentos, fotos)
            copias.close()

            fase = "persistencia"
            with _medir(resumen, "persistencia"), closing(conectar(autocommit=True)) as conn:
                with conn.transaction(force_rollback=not apply), conn.cursor() as cur:
                    resumen["transaccion_persistencia_iniciada"] = True
                    cur.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
                    if informe is not None:
                        cur.execute("LOCK TABLE preguntas IN SHARE MODE")
                        modelos_preguntas = {
                            m: modelo for m, modelo in (("minilm", texto), ("clip", clip)) if modelo is not None
                        }
                        try:
                            validar_informe_preguntas(
                                cur, informe, modelos_preguntas,
                                total_esperado=20 if seleccion.modo == "completo" else None,
                            )
                        except (KeyError, TypeError, AttributeError) as exc:
                            raise ErrorIngesta("El formato del informe de preguntas es inválido.") from exc
                    _bloquear(cur, seleccion)
                    _revalidar_fuentes(cur, seleccion, raiz, fuentes, imagenes)
                    resumen["registros"] = persistir(cur, fuentes, fragmentos, vectores, fotos)
                    commit_en_curso = apply
                commit_en_curso = False
                if apply:
                    resumen["resultado"] = "COMMIT"
                    resumen["insertados_almacenados"] = sum(r["insertados"] for r in resumen["registros"].values())
        return resumen
    except (Exception, KeyboardInterrupt) as exc:
        if commit_en_curso and (
            isinstance(exc, KeyboardInterrupt)
            or isinstance(exc, psycopg.Error) and (
                not exc.sqlstate or exc.sqlstate.startswith("08") or exc.sqlstate in ("57P01", "57P02")
            )
        ):
            resumen["resultado"] = "INDETERMINADO"
            resumen["insertados_almacenados"] = None
        resumen["error"] = _mensaje_error(exc, fase)
        if isinstance(exc, Discrepancia):
            resumen["discrepancias"].append(resumen["error"])
        raise EjecucionFallida(resumen) from exc


def _entero_positivo(valor: str) -> int:
    numero = int(valor)
    if numero < 1:
        raise argparse.ArgumentTypeError("Se requiere un tamaño de lote positivo.")
    return numero


def _ruta_resumen(nombre: str) -> Path:
    raiz = PROJECT_ROOT.resolve()
    salida = raiz / "outputs"
    if (
        Path(nombre).name != nombre or any(c in nombre for c in ("/", "\\", ":"))
        or not nombre.lower().endswith(".json") or salida.resolve() != salida
    ):
        raise ErrorIngesta("--resumen requiere un nombre .json simple dentro de outputs/.")
    salida.mkdir(exist_ok=True)
    destino = salida / nombre
    if destino.resolve() != destino or (destino.exists() and not destino.is_file()):
        raise ErrorIngesta("--resumen requiere un archivo JSON regular dentro de outputs/.")
    return destino


def _guardar_resumen(destino: Path, contenido: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destino.parent, delete=False) as archivo:
        temporal = Path(archivo.name)
        try:
            archivo.write(contenido + "\n")
            archivo.close()
            temporal.replace(destino)
        finally:
            temporal.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vectoriza una selección de Neon. Por defecto ejecuta ROLLBACK.")
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument("--piloto", action="store_const", const="piloto", dest="modo", help="Exige selectores explícitos.")
    modo.add_argument("--completo", action="store_const", const="completo", dest="modo", help="40 documentos y/o 60 fotos.")
    parser.add_argument("--modalidad", choices=("texto", "imagenes", "ambos"), default="ambos")
    parser.add_argument("--expediente", action="append", default=[], help="Radicado del piloto (repetir dos veces).")
    parser.add_argument("--documento", action="append", default=[], help="Ruta SQL del documento piloto (repetir cinco veces).")
    parser.add_argument("--foto", action="append", default=[], help="Código de foto del piloto (repetir cinco veces).")
    parser.add_argument("--lote-texto", type=_entero_positivo, default=32)
    parser.add_argument("--lote-imagen", type=_entero_positivo, default=8)
    parser.add_argument("--dispositivo", choices=("cpu", "cuda"), default="cpu")
    efecto = parser.add_mutually_exclusive_group()
    efecto.add_argument("--inventario", action="store_true", help="Valida y enumera fuentes sin cargar modelos.")
    efecto.add_argument("--apply", action="store_true", help="Confirma la transacción tras validar el informe y la cobertura.")
    parser.add_argument("--revision-preguntas-texto", help="Comprobación opcional de la revisión MiniLM esperada.")
    parser.add_argument("--revision-preguntas-clip", help="Comprobación opcional de la revisión OpenCLIP esperada.")
    parser.add_argument("--informe-preguntas", type=Path, help="JSON de auditoría o actualización confirmada de preguntas.")
    parser.add_argument("--resumen", metavar="ARCHIVO.json", help="Guarda el resumen también en outputs/.")
    args = parser.parse_args(argv)
    try:
        destino = _ruta_resumen(args.resumen) if args.resumen is not None else None
    except (ErrorIngesta, OSError) as exc:
        parser.error(_mensaje_error(exc, "preparación del resumen"))

    codigo = 0
    try:
        resumen = ejecutar_pipeline(
            Seleccion(args.modo, args.modalidad, tuple(args.expediente), tuple(args.documento), tuple(args.foto)),
            apply=args.apply, inventario=args.inventario, lote_texto=args.lote_texto,
            lote_imagen=args.lote_imagen, dispositivo=args.dispositivo,
            revision_preguntas_texto=args.revision_preguntas_texto,
            revision_preguntas_clip=args.revision_preguntas_clip,
            informe_preguntas=args.informe_preguntas,
        )
    except EjecucionFallida as exc:
        resumen = exc.resumen
        codigo = 1
    contenido = json.dumps(resumen, ensure_ascii=False, indent=2)
    print(contenido)
    if destino is not None:
        try:
            _guardar_resumen(destino, contenido)
        except OSError:
            print("No se pudo guardar el JSON en outputs/. El resultado transaccional está en el resumen.", file=sys.stderr)
            return 1
    return codigo


if __name__ == "__main__":
    raise SystemExit(main())
