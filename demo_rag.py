"""Consola RAG multimodal con transacciones PostgreSQL de solo lectura."""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

import groq
import psycopg
from dotenv import dotenv_values
from psycopg.conninfo import conninfo_to_dict

from src.modelos import (
    DIM_EMBEDDING_CLIP,
    DIM_EMBEDDING_TEXTO,
    IDENTIDAD_CLIP,
    MODELO_EMBEDDING_TEXTO,
    REVISION_TEXTO,
    SHA256_CLIP,
    SHA256_TEXTO,
    cargar_modelo_texto,
)
from src.rag.db import ESTRATEGIAS_VALIDAS, clamp_score, formatear_vector_pg
from src.rag.generator import construir_prompt_usuario, generar_respuesta_groq
from src.rag.vectorizar_preguntas import (
    PreguntaDemasiadoLarga,
    cargar_modelo_clip,
    codificar_texto_clip,
    codificar_texto_minilm,
)

BASE_DIR = Path(__file__).resolve().parent
MODOS_TLS = {"require", "verify-ca", "verify-full"}
TIMEOUT_CONEXION = 10
TIMEOUT_GROQ = 15.0
MAX_LIMIT_SQL = 2**63 - 1


class ErrorConsola(ValueError):
    """Error cuyo mensaje puede mostrarse sin exponer detalles de conexión."""


def cargar_configuracion(ruta_env: Path = BASE_DIR / ".env") -> tuple[str, str]:
    """Lee las dos fuentes sin modificar el entorno del proceso."""
    try:
        with ruta_env.open(encoding="utf-8-sig") as archivo:
            archivo_env = dotenv_values(stream=archivo, interpolate=False)
    except FileNotFoundError:
        archivo_env = {}
    except (OSError, UnicodeError):
        raise ErrorConsola("No se pudo leer el .env de la raíz. Revisa permisos y codificación UTF-8.") from None

    valores = {}
    for nombre in ("DATABASE_URL", "GROQ_API_KEY"):
        entorno = os.getenv(nombre, "").strip()
        archivo = (archivo_env.get(nombre) or "").strip()
        if entorno and archivo and entorno != archivo:
            raise ErrorConsola(f"{nombre} difiere entre el entorno y .env. Unifica los valores o deja una sola fuente.")
        valor = entorno or archivo
        if not valor:
            raise ErrorConsola(f"Falta {nombre}. Configúrala en el entorno o en el .env de la raíz.")
        if "reemplazar" in valor.lower() or "usuario:password" in valor.lower():
            raise ErrorConsola(f"{nombre} contiene un valor de ejemplo. Configura un valor válido.")
        if "\x00" in valor:
            raise ErrorConsola(f"{nombre} contiene un carácter nulo.")
        valores[nombre] = valor

    url, clave = valores["DATABASE_URL"], valores["GROQ_API_KEY"]
    try:
        modo_ssl = conninfo_to_dict(url).get("sslmode")
    except (psycopg.Error, ValueError):
        raise ErrorConsola("DATABASE_URL no tiene un formato válido para PostgreSQL.") from None
    if modo_ssl not in MODOS_TLS:
        raise ErrorConsola("DATABASE_URL debe incluir sslmode=require, verify-ca o verify-full.")
    if any(caracter.isspace() for caracter in clave):
        raise ErrorConsola("GROQ_API_KEY contiene espacios o saltos de línea.")
    return url, clave


@contextmanager
def conexion_lectura(url: str) -> Iterator[psycopg.Connection]:
    """Exige TLS y configura cada transacción de esta conexión como solo lectura."""
    with closing(psycopg.connect(
        url, connect_timeout=TIMEOUT_CONEXION, gssencmode="disable", autocommit=False,
    )) as conn:
        if not conn.pgconn.ssl_in_use:
            raise ErrorConsola("El cliente PostgreSQL no negoció TLS.")
        conn.read_only = True
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        yield conn


def verificar_transaccion(conn: psycopg.Connection) -> None:
    with conn.cursor() as cur:
        cur.execute("""
            SELECT current_setting('transaction_read_only'),
                   current_setting('transaction_isolation')
        """)
        if cur.fetchone() != ("on", "repeatable read"):
            raise ErrorConsola("PostgreSQL debe operar en solo lectura con aislamiento REPEATABLE READ.")


def identificar_expediente(valor: str) -> UUID | str:
    limpio = valor.strip()
    if not limpio or "\x00" in limpio:
        raise ErrorConsola("--expediente requiere un código de radicado o un UUID válido.")
    try:
        return UUID(limpio)
    except ValueError:
        if len(limpio) > 30:
            raise ErrorConsola("--expediente requiere un radicado de hasta 30 caracteres o un UUID válido.") from None
        return limpio


def resolver_expediente_id(conn: Any, valor: str | UUID | None) -> str | None:
    """Resuelve un radicado o UUID después de comprobar que el expediente existe."""
    if valor is None:
        return None
    identificador = identificar_expediente(valor) if isinstance(valor, str) else valor
    with conn.cursor() as cur:
        if isinstance(identificador, UUID):
            cur.execute(
                "SELECT id FROM public.expedientes_judiciales WHERE id = %s",
                (identificador,),
            )
        else:
            cur.execute(
                "SELECT id FROM public.expedientes_judiciales WHERE codigo_radicado = %s",
                (identificador,),
            )
        fila = cur.fetchone()
    if fila is None:
        raise ErrorConsola(f"No existe el expediente con identificador {str(identificador)!r}.")
    return str(fila[0])


def buscar_fragmentos_texto(
    conn: Any,
    vector_pg: str,
    estrategia: str,
    top_k: int,
    expediente_id: str | None = None,
) -> list[dict[str, Any]]:
    """Consulta solo lectura en embeddings_texto ordenada por distancia coseno."""
    with conn.cursor() as cur:
        if expediente_id:
            cur.execute(
                """
                SELECT d.titulo,
                       d.ruta_archivo,
                       et.chunk_index,
                       et.chunk_texto,
                       (et.embedding <=> %s::vector) AS distancia
                FROM public.embeddings_texto et
                JOIN public.documentos_forenses d ON d.id = et.documento_id
                LEFT JOIN public.peritajes per ON per.id = d.peritaje_id
                WHERE et.estrategia_chunking = %s
                  AND et.modelo_vectorizador = %s
                  AND et.metadata->>'revision' = %s
                  AND et.metadata->>'checkpoint_sha256' = %s
                  AND (d.expediente_id = %s OR per.expediente_id = %s)
                ORDER BY et.embedding <=> %s::vector ASC, et.id ASC
                LIMIT %s
                """,
                (
                    vector_pg,
                    estrategia,
                    MODELO_EMBEDDING_TEXTO,
                    REVISION_TEXTO,
                    SHA256_TEXTO,
                    expediente_id,
                    expediente_id,
                    vector_pg,
                    top_k,
                ),
            )
        else:
            cur.execute(
                """
                SELECT d.titulo,
                       d.ruta_archivo,
                       et.chunk_index,
                       et.chunk_texto,
                       (et.embedding <=> %s::vector) AS distancia
                FROM public.embeddings_texto et
                JOIN public.documentos_forenses d ON d.id = et.documento_id
                WHERE et.estrategia_chunking = %s
                  AND et.modelo_vectorizador = %s
                  AND et.metadata->>'revision' = %s
                  AND et.metadata->>'checkpoint_sha256' = %s
                ORDER BY et.embedding <=> %s::vector ASC, et.id ASC
                LIMIT %s
                """,
                (
                    vector_pg,
                    estrategia,
                    MODELO_EMBEDDING_TEXTO,
                    REVISION_TEXTO,
                    SHA256_TEXTO,
                    vector_pg,
                    top_k,
                ),
            )
        filas = cur.fetchall()

    return [
        {
            "titulo": titulo,
            "ruta_archivo": ruta_archivo,
            "chunk_index": chunk_index,
            "chunk_texto": chunk_texto,
            "similitud": clamp_score(1.0 - float(distancia), -1.0, 1.0),
        }
        for titulo, ruta_archivo, chunk_index, chunk_texto, distancia in filas
    ]


def buscar_imagenes_clip(
    conn: Any,
    vector_clip_pg: str,
    top_k_img: int,
    expediente_id: str | None = None,
) -> list[dict[str, Any]]:
    """Consulta solo lectura texto -> imagen en embeddings_imagen (CLIP)."""
    if top_k_img <= 0:
        return []

    with conn.cursor() as cur:
        if expediente_id:
            cur.execute(
                """
                SELECT f.codigo_foto,
                       f.tipo_encuadre,
                       f.descripcion_tecnica,
                       f.url_almacenamiento,
                       (ei.embedding <=> %s::vector) AS distancia
                FROM public.embeddings_imagen ei
                JOIN public.fotografias_evidencia f ON f.id = ei.fotografia_id
                JOIN public.evidencias ev ON ev.id = f.evidencia_id
                WHERE ei.modelo_vectorizador = %s
                  AND ei.metadata->>'checkpoint_sha256' = %s
                  AND ev.expediente_id = %s
                ORDER BY ei.embedding <=> %s::vector ASC, ei.id ASC
                LIMIT %s
                """,
                (
                    vector_clip_pg,
                    IDENTIDAD_CLIP,
                    SHA256_CLIP,
                    expediente_id,
                    vector_clip_pg,
                    top_k_img,
                ),
            )
        else:
            cur.execute(
                """
                SELECT f.codigo_foto,
                       f.tipo_encuadre,
                       f.descripcion_tecnica,
                       f.url_almacenamiento,
                       (ei.embedding <=> %s::vector) AS distancia
                FROM public.embeddings_imagen ei
                JOIN public.fotografias_evidencia f ON f.id = ei.fotografia_id
                WHERE ei.modelo_vectorizador = %s
                  AND ei.metadata->>'checkpoint_sha256' = %s
                ORDER BY ei.embedding <=> %s::vector ASC, ei.id ASC
                LIMIT %s
                """,
                (
                    vector_clip_pg,
                    IDENTIDAD_CLIP,
                    SHA256_CLIP,
                    vector_clip_pg,
                    top_k_img,
                ),
            )
        filas = cur.fetchall()

    return [
        {
            "codigo_foto": codigo_foto,
            "tipo_encuadre": tipo_encuadre,
            "descripcion_tecnica": descripcion_tecnica,
            "url_almacenamiento": url_almacenamiento,
            "similitud": clamp_score(1.0 - float(distancia), -1.0, 1.0),
        }
        for codigo_foto, tipo_encuadre, descripcion_tecnica, url_almacenamiento, distancia in filas
    ]


def mostrar_imagenes_matplotlib(imagenes: list[dict[str, Any]], pregunta: str) -> None:
    """Abre el visor con las fotografías locales que se pueden decodificar."""
    import matplotlib.pyplot as plt
    from PIL import Image

    disponibles: list[tuple[dict[str, Any], Image.Image]] = []
    for img in imagenes:
        codigo = img["codigo_foto"]
        ruta_raw = img.get("url_almacenamiento")
        if not ruta_raw:
            print(f"[Aviso] {codigo}: falta la ruta de la fotografía.")
            continue
        ruta_local = Path(ruta_raw)
        try:
            ruta = BASE_DIR / ruta_local
            if not ruta.is_file():
                ruta = ruta_local
            with Image.open(ruta) as foto:
                disponibles.append((img, foto.convert("RGB")))
        except FileNotFoundError:
            print(f"[Aviso] {codigo}: no se encontró la fotografía local.")
        except (OSError, ValueError, Image.DecompressionBombError):
            print(f"[Aviso] {codigo}: no se pudo leer la fotografía local.")

    if not disponibles:
        return

    n = len(disponibles)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    try:
        fig.suptitle(f"Fotografías recuperadas (CLIP) — {pregunta[:70]}", fontsize=11)
        for ax, (img, foto) in zip(axes[0], disponibles):
            ax.imshow(foto)
            ax.axis("off")
            ax.set_title(
                f"{img['codigo_foto']} ({img['tipo_encuadre']})\nsimilitud={img['similitud']:.4f}",
                fontsize=10,
            )
        fig.tight_layout()
        print("(Cierra la ventana de imágenes para continuar con la siguiente pregunta...)")
        plt.show()
    finally:
        plt.close(fig)


def parsear_argumentos(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chat interactivo multimodal de solo lectura sobre el pipeline RAG en Neon."
    )
    parser.add_argument(
        "--estrategia",
        default="fixed_size",
        choices=ESTRATEGIAS_VALIDAS,
        help="Estrategia de chunking a consultar (por defecto: fixed_size).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Fragmentos de texto a recuperar.")
    parser.add_argument("--top-k-img", type=int, default=2, help="Fotografías CLIP a recuperar (0 para desactivar).")
    parser.add_argument(
        "--expediente",
        help="Filtro opcional por código (ej. EXP-001) o UUID de expediente.",
    )
    parser.add_argument(
        "--incluir-imagenes",
        action="store_true",
        help="Incluye los metadatos de las fotos recuperadas en el prompt de Groq.",
    )
    parser.add_argument(
        "--mostrar-imagenes",
        action="store_true",
        help="Abre una ventana de Matplotlib con las fotografías locales recuperadas.",
    )
    args = parser.parse_args(argv)
    if not 1 <= args.top_k <= MAX_LIMIT_SQL:
        parser.error("--top-k debe ser un entero positivo dentro del rango de LIMIT de PostgreSQL.")
    if not 0 <= args.top_k_img <= MAX_LIMIT_SQL:
        parser.error("--top-k-img debe ser un entero no negativo dentro del rango de LIMIT de PostgreSQL.")
    if args.top_k_img == 0 and (args.incluir_imagenes or args.mostrar_imagenes):
        parser.error("--incluir-imagenes y --mostrar-imagenes requieren --top-k-img mayor que 0.")
    if args.expediente is not None:
        try:
            args.expediente = identificar_expediente(args.expediente)
        except ErrorConsola as exc:
            parser.error(str(exc))
    return args


def imprimir_resultados(contextos: list[dict[str, Any]], imagenes: list[dict[str, Any]]) -> None:
    if contextos:
        print("\n--- Fragmentos de texto recuperados (MiniLM / pgvector) ---")
        for i, contexto in enumerate(contextos, start=1):
            print(
                f"[{i}] {contexto['titulo']} (chunk {contexto['chunk_index']}) | "
                f"similitud={contexto['similitud']:.4f}"
            )
    if imagenes:
        print("\n--- Fotografías recuperadas (OpenCLIP / pgvector) ---")
        for i, img in enumerate(imagenes, start=1):
            desc = (img["descripcion_tecnica"] or "Sin descripción")[:90]
            print(
                f"[IMG-{i}] {img['codigo_foto']} ({img['tipo_encuadre']}) | "
                f"similitud={img['similitud']:.4f} | {desc} | {img['url_almacenamiento']}"
            )


def generar_en_consola(cliente: groq.Groq, prompt: str) -> str | None:
    try:
        respuesta = generar_respuesta_groq(prompt, max_reintentos=0, groq_client=cliente)
        return respuesta["respuesta"]
    except (groq.APIError, RuntimeError) as exc:
        causa = exc.__cause__ if isinstance(exc, RuntimeError) else exc
        if getattr(causa, "status_code", None) == 429:
            print("[Aviso] Groq alcanzó su límite de cuota o de tasa (HTTP 429). Intenta más tarde.")
        elif isinstance(causa, groq.APIConnectionError):
            print("[Aviso] Groq no respondió. Revisa la conexión o intenta otra pregunta.")
        elif isinstance(causa, groq.APIStatusError):
            print(f"[Aviso] Groq devolvió HTTP {causa.status_code}.")
        else:
            print("[Aviso] Groq no devolvió una respuesta utilizable.")
        return None


def ejecutar_sesion(
    args: argparse.Namespace,
    url: str,
    expediente_id: str | None,
    st_model: Any,
    clip_bundle: tuple[Any, Any] | None,
    cliente: groq.Groq,
) -> None:
    while True:
        try:
            pregunta = input("Pregunta > ").strip()
        except EOFError:
            print("\nSaliendo.")
            return
        if not pregunta:
            print("[Aviso] Escribe una pregunta.")
            continue
        if pregunta.lower() in {"salir", "exit", "quit"}:
            return

        t0 = time.perf_counter()
        try:
            vec_texto, _, _ = codificar_texto_minilm(pregunta, st_model=st_model, estricto_tokens=True)
            texto_pg = formatear_vector_pg(vec_texto, DIM_EMBEDDING_TEXTO)
            clip_pg = None
            if clip_bundle is not None:
                vec_clip, _, _ = codificar_texto_clip(pregunta, clip_bundle=clip_bundle, estricto_tokens=True)
                clip_pg = formatear_vector_pg(vec_clip, DIM_EMBEDDING_CLIP)
        except PreguntaDemasiadoLarga as exc:
            print(f"[Aviso] {exc} Acorta la pregunta e inténtalo de nuevo.")
            continue
        except (ValueError, RuntimeError) as exc:
            print(f"[Aviso] No se pudo codificar la pregunta ({type(exc).__name__}). Intenta otra.")
            continue

        try:
            with conexion_lectura(url) as conn, conn.transaction():
                contextos = buscar_fragmentos_texto(conn, texto_pg, args.estrategia, args.top_k, expediente_id)
                imagenes = (
                    buscar_imagenes_clip(conn, clip_pg, args.top_k_img, expediente_id)
                    if clip_pg is not None else []
                )
        except (psycopg.Error, ErrorConsola):
            print("[Aviso] No se pudo recuperar contexto de PostgreSQL. Puedes intentar otra pregunta.")
            continue
        t_recup_ms = (time.perf_counter() - t0) * 1000

        contextos_utiles = [c for c in contextos if (c["chunk_texto"] or "").strip()]
        imprimir_resultados(contextos_utiles, imagenes)
        if contextos_utiles:
            prompt = construir_prompt_usuario(
                pregunta, contextos_utiles, imagenes=imagenes,
                incluir_imagenes_en_prompt=args.incluir_imagenes,
            )
            t1 = time.perf_counter()
            respuesta = generar_en_consola(cliente, prompt)
            t_gen_ms = (time.perf_counter() - t1) * 1000
            if respuesta:
                print(f"\n--- Respuesta del LLM (Groq) ---\n{respuesta}")
            print(f"\n[Tiempos] Recuperación: {t_recup_ms:.1f} ms | Generación: {t_gen_ms:.1f} ms\n")
        else:
            if not contextos and not imagenes:
                print("\nNo se encontraron resultados para esa consulta.")
            print("Contexto documental insuficiente para generar una respuesta.")
            print(f"[Tiempos] Recuperación: {t_recup_ms:.1f} ms\n")

        if args.mostrar_imagenes and imagenes:
            try:
                mostrar_imagenes_matplotlib(imagenes, pregunta)
            except (ImportError, OSError, RuntimeError, ValueError):
                print("[Aviso] No se pudo abrir el visor local de imágenes.")


def main(argv: list[str] | None = None) -> int:
    args = parsear_argumentos(argv)
    try:
        url, clave = cargar_configuracion()
        with conexion_lectura(url) as conn, conn.transaction():
            verificar_transaccion(conn)
            expediente_id = resolver_expediente_id(conn, args.expediente)

        try:
            print(f"Cargando modelo de texto ({MODELO_EMBEDDING_TEXTO})...")
            st_model = cargar_modelo_texto()
            clip_bundle = None
            if args.top_k_img > 0:
                print(f"Cargando modelo visual ({IDENTIDAD_CLIP})...")
                clip_bundle = cargar_modelo_clip()
        except Exception as exc:
            print(f"[Error] No se pudieron cargar los modelos ({type(exc).__name__}).", file=sys.stderr)
            return 1

        print(
            f"\nListo. Estrategia: {args.estrategia} | top-k texto: {args.top_k} | "
            f"top-k img: {args.top_k_img} | expediente: {args.expediente or 'todos'} | "
            f"imágenes en prompt: {args.incluir_imagenes} | visor: {args.mostrar_imagenes}"
        )
        if args.incluir_imagenes:
            print("Groq recibe metadatos de las fotos. Los píxeles se usan solo en el visor local.")
        print("Escribe 'salir' para terminar.\n")

        with groq.Groq(api_key=clave, timeout=TIMEOUT_GROQ, max_retries=0) as cliente:
            ejecutar_sesion(args, url, expediente_id, st_model, clip_bundle, cliente)
    except ErrorConsola as exc:
        print(f"[Error] {exc}", file=sys.stderr)
        return 1
    except psycopg.Error:
        print("[Error] No se pudo verificar PostgreSQL. Revisa el acceso, DATABASE_URL y TLS.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nSaliendo por interrupción.")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
