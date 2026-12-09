"""Demo interactiva multimodal (texto + imagenes CLIP) de solo lectura.

No modifica archivos en src/ ni inserta filas en Neon (consultas/evaluaciones).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from sentence_transformers import SentenceTransformer

from src.rag.db import (
    cargar_entorno,
    clamp_score,
    formatear_vector_pg,
    get_connection,
    validar_estrategia,
)
from src.rag.generator import construir_prompt_usuario, generar_respuesta_groq
from src.rag.retriever import (
    IDENTIDAD_CLIP,
    MODELO_EMBEDDING_TEXTO,
    REVISION_TEXTO,
    SHA256_CLIP,
    SHA256_TEXTO,
)
from src.rag.vectorizar_preguntas import (
    cargar_modelo_clip,
    codificar_texto_clip,
    codificar_texto_minilm,
)

BASE_DIR = Path(__file__).resolve().parent


def resolver_expediente_id(conn: Any, valor: str | None) -> str | None:
    """Resuelve un UUID o codigo (ej. EXP-001) al id del expediente en Neon."""
    if not valor:
        return None
    limpio = valor.strip()
    try:
        return str(UUID(limpio))
    except ValueError:
        pass

    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'expedientes'
              AND data_type IN ('character varying', 'text')
            ORDER BY ordinal_position
            """
        )
        columnas = [r[0] for r in cur.fetchall()]
        for col in columnas:
            cur.execute(
                f'SELECT id FROM expedientes WHERE "{col}" = %s LIMIT 1',
                (limpio,),
            )
            fila = cur.fetchone()
            if fila:
                return str(fila[0])

    raise ValueError(f"No se encontro ningun expediente con identificador '{limpio}'.")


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
                FROM embeddings_texto et
                JOIN documentos_forenses d ON d.id = et.documento_id
                LEFT JOIN peritajes per ON per.id = d.peritaje_id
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
                FROM embeddings_texto et
                JOIN documentos_forenses d ON d.id = et.documento_id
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
                FROM embeddings_imagen ei
                JOIN fotografias_evidencia f ON f.id = ei.fotografia_id
                JOIN evidencias ev ON ev.id = f.evidencia_id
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
                FROM embeddings_imagen ei
                JOIN fotografias_evidencia f ON f.id = ei.fotografia_id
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
    """Abre una ventana de matplotlib con las fotografias recuperadas lado a lado."""
    import matplotlib.pyplot as plt
    from PIL import Image

    disponibles: list[tuple[dict[str, Any], Path]] = []
    for img in imagenes:
        ruta_raw = img.get("url_almacenamiento") or ""
        ruta = Path(ruta_raw)
        if not ruta.is_absolute():
            candidata = BASE_DIR / ruta
            ruta = candidata if candidata.exists() else ruta
        if ruta.exists():
            disponibles.append((img, ruta))
        else:
            print(f"[Aviso] No se encontro el archivo local: {ruta_raw}")

    if not disponibles:
        return

    n = len(disponibles)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    fig.suptitle(f"Fotografias recuperadas (CLIP) — {pregunta[:70]}", fontsize=11)

    for idx, (img, ruta) in enumerate(disponibles):
        ax = axes[0, idx]
        with Image.open(ruta) as pil_img:
            ax.imshow(pil_img.convert("RGB"))
        ax.axis("off")
        ax.set_title(
            f"{img['codigo_foto']} ({img['tipo_encuadre']})\nsimilitud={img['similitud']:.4f}",
            fontsize=10,
        )

    plt.tight_layout()
    print("(Cierra la ventana de imagenes para continuar con la siguiente pregunta...)")
    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chat interactivo multimodal de solo lectura sobre el pipeline RAG en Neon."
    )
    parser.add_argument(
        "--estrategia",
        default="fixed_size",
        choices=["fixed_size", "sentence_aware", "semantic"],
        help="Estrategia de chunking a consultar (por defecto: fixed_size).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Fragmentos de texto a recuperar.")
    parser.add_argument("--top-k-img", type=int, default=2, help="Fotografias CLIP a recuperar (0 para desactivar).")
    parser.add_argument(
        "--expediente",
        default=None,
        help="Filtro opcional por codigo (ej. EXP-001) o UUID de expediente.",
    )
    parser.add_argument(
        "--incluir-imagenes",
        action="store_true",
        help="Incluye los metadatos de las fotos recuperadas dentro del prompt enviado al LLM.",
    )
    parser.add_argument(
        "--mostrar-imagenes",
        action="store_true",
        help="Abre una ventana de matplotlib mostrando las fotografias recuperadas.",
    )
    args = parser.parse_args()
    estrategia = validar_estrategia(args.estrategia)

    cargar_entorno()
    print(f"Cargando modelo de texto ({MODELO_EMBEDDING_TEXTO})...")
    st_model = SentenceTransformer(MODELO_EMBEDDING_TEXTO)

    clip_bundle = None
    if args.top_k_img > 0:
        print(f"Cargando modelo visual ({IDENTIDAD_CLIP})...")
        clip_bundle = cargar_modelo_clip()

    with get_connection(autocommit=True) as conn:
        expediente_id = resolver_expediente_id(conn, args.expediente)
        etiqueta_exp = args.expediente or "todos"
        print(
            f"\nListo. Estrategia: {estrategia} | top-k texto: {args.top_k} | "
            f"top-k img: {args.top_k_img} | expediente: {etiqueta_exp} | "
            f"imagenes en prompt: {args.incluir_imagenes} | visor: {args.mostrar_imagenes}"
        )
        print("Modo solo lectura (no modifica Neon). Escribe 'salir' para terminar.\n")

        while True:
            try:
                pregunta = input("Pregunta > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSaliendo.")
                break

            if not pregunta:
                continue
            if pregunta.lower() in {"salir", "exit", "quit"}:
                break

            t0 = time.perf_counter()
            vec_texto, _, _ = codificar_texto_minilm(
                pregunta, st_model=st_model, estricto_tokens=False
            )
            contextos = buscar_fragmentos_texto(
                conn, formatear_vector_pg(vec_texto), estrategia, args.top_k, expediente_id
            )

            imagenes: list[dict[str, Any]] = []
            if clip_bundle is not None and args.top_k_img > 0:
                vec_clip, _, _ = codificar_texto_clip(
                    pregunta, clip_bundle=clip_bundle, estricto_tokens=False
                )
                imagenes = buscar_imagenes_clip(
                    conn, formatear_vector_pg(vec_clip), args.top_k_img, expediente_id
                )
            t_recup_ms = (time.perf_counter() - t0) * 1000

            if not contextos and not imagenes:
                print("\nNo se encontraron resultados para esa consulta.\n")
                continue

            prompt = construir_prompt_usuario(
                pregunta,
                contextos,
                imagenes=imagenes,
                incluir_imagenes_en_prompt=args.incluir_imagenes,
            )

            t1 = time.perf_counter()
            res = generar_respuesta_groq(prompt)
            t_gen_ms = (time.perf_counter() - t1) * 1000

            texto_respuesta = (
                res.get("respuesta")
                or res.get("respuesta_generada")
                or res.get("contenido")
                or res.get("texto")
                or str(res)
            )

            print("\n--- Fragmentos de texto recuperados (MiniLM / pgvector) ---")
            for i, c in enumerate(contextos, start=1):
                print(
                    f"[{i}] {c['titulo']} (chunk {c['chunk_index']}) | similitud={c['similitud']:.4f}"
                )

            if imagenes:
                print("\n--- Fotografias recuperadas (OpenCLIP / pgvector) ---")
                for i, img in enumerate(imagenes, start=1):
                    desc = (img["descripcion_tecnica"] or "Sin descripcion")[:90]
                    print(
                        f"[IMG-{i}] {img['codigo_foto']} ({img['tipo_encuadre']}) | "
                        f"similitud={img['similitud']:.4f} | {desc} | {img['url_almacenamiento']}"
                    )

            print("\n--- Respuesta del LLM (Groq) ---")
            print(texto_respuesta)
            print(
                f"\n[Tiempos] Recuperacion: {t_recup_ms:.1f} ms | Generacion: {t_gen_ms:.1f} ms\n"
            )

            if args.mostrar_imagenes and imagenes:
                mostrar_imagenes_matplotlib(imagenes, pregunta)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())