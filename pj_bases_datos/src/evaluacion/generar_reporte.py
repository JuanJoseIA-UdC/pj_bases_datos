"""Generacion de tablas (CSV/Markdown) y graficas directamente desde Neon.

Consulta ``evaluaciones JOIN consultas JOIN preguntas`` en Neon y exporta en ``reports/``:
- ``detalle_evaluaciones.csv``: todas las evaluaciones por consulta.
- ``resumen_estrategias.csv``: promedio, desviacion estandar, minimo, mediana y maximo.
- ``resumen_estrategias.md``: tablas listas para el informe final de 12 paginas.
- ``grafica_barras_metricas.png``: barras agrupadas por metrica y estrategia (+/- 1 DE).
- ``grafica_boxplot_metricas.png``: distribucion por estrategia y metrica.

Uso desde ``pj_bases_datos/``:
    python -m src.evaluacion.generar_reporte
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.db import ESTRATEGIAS_VALIDAS, PROJECT_ROOT, get_connection

METRICAS_INFO: list[tuple[str, str]] = [
    ("faithfulness", "Faithfulness"),
    ("answer_relevancy", "Answer Relevancy"),
    ("context_recall", "Context Recall"),
]

ETIQUETAS_ESTRATEGIA: dict[str, str] = {
    "fixed_size": "Fixed-size",
    "sentence_aware": "Sentence-aware",
    "semantic": "Semantic",
}

COLORES_ESTRATEGIA: dict[str, str] = {
    "fixed_size": "#2B5C8F",
    "sentence_aware": "#2E8B57",
    "semantic": "#D97724",
}


def _cargar_mapa_tipo_pregunta() -> dict[str, str]:
    """Lee (en solo lectura) tipo_consulta desde data/parte{1,2}/preguntas.json."""
    mapa: dict[str, str] = {}
    for parte in ("parte1", "parte2"):
        ruta = PROJECT_ROOT / "data" / parte / "preguntas.json"
        if not ruta.exists():
            continue
        datos = json.loads(ruta.read_text(encoding="utf-8"))
        for item in datos:
            texto = (item.get("texto_pregunta") or "").strip()
            tipo = item.get("tipo_consulta") or "sin_clasificar"
            if texto:
                mapa[texto] = str(tipo)
    return mapa


def cargar_evaluaciones_neon() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Consulta directamente Neon y retorna (df_evaluaciones, df_chunks)."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id::text AS consulta_id,
                       c.pregunta_id::text AS pregunta_id,
                       e.codigo_radicado,
                       p.texto_pregunta,
                       c.estrategia_chunking,
                       c.modelo_llm,
                       ev.modelo_evaluador,
                       ev.faithfulness,
                       ev.answer_relevancy,
                       ev.context_recall,
                       c.fecha_hora,
                       ev.fecha_evaluacion,
                       (SELECT COUNT(*)
                        FROM resultados_recuperacion rr
                        WHERE rr.consulta_id = c.id
                          AND rr.embedding_texto_id IS NOT NULL) AS chunks_recuperados,
                       (SELECT AVG(rr.score_similitud)
                        FROM resultados_recuperacion rr
                        WHERE rr.consulta_id = c.id
                          AND rr.embedding_texto_id IS NOT NULL) AS similitud_promedio
                FROM evaluaciones ev
                JOIN consultas c ON c.id = ev.consulta_id
                JOIN preguntas p ON p.id = c.pregunta_id
                LEFT JOIN expedientes_judiciales e ON e.id = p.expediente_id
                ORDER BY c.estrategia_chunking, e.codigo_radicado NULLS LAST, p.id
                """
            )
            cols = [desc.name for desc in cur.description]
            filas = cur.fetchall()

            cur.execute(
                """
                SELECT estrategia_chunking,
                       COUNT(*) AS total_chunks,
                       COUNT(DISTINCT documento_id) AS documentos_cubiertos,
                       ROUND(AVG(LENGTH(chunk_texto))::numeric, 1) AS longitud_media_chars
                FROM embeddings_texto
                GROUP BY estrategia_chunking
                ORDER BY estrategia_chunking
                """
            )
            cols_chunks = [desc.name for desc in cur.description]
            filas_chunks = cur.fetchall()

    df_eval = pd.DataFrame(filas, columns=cols)
    df_chunks = pd.DataFrame(filas_chunks, columns=cols_chunks)

    if not df_eval.empty:
        mapa_tipo = _cargar_mapa_tipo_pregunta()
        df_eval["tipo_consulta"] = df_eval["texto_pregunta"].map(
            lambda t: mapa_tipo.get(str(t).strip(), "sin_clasificar")
        )
        for col in ("faithfulness", "answer_relevancy", "context_recall", "similitud_promedio"):
            df_eval[col] = pd.to_numeric(df_eval[col], errors="coerce")

    return df_eval, df_chunks


def calcular_resumen(df_eval: pd.DataFrame) -> pd.DataFrame:
    """Calcula estadisticos por estrategia y metrica."""
    filas: list[dict[str, Any]] = []
    estrategias_presentes = [
        e for e in ESTRATEGIAS_VALIDAS if e in set(df_eval["estrategia_chunking"])
    ]
    for est in estrategias_presentes:
        sub = df_eval[df_eval["estrategia_chunking"] == est]
        for col, etiqueta in METRICAS_INFO:
            serie = sub[col].dropna()
            n_validos = int(serie.shape[0])
            n_nulos = int(sub.shape[0] - n_validos)
            if n_validos > 0:
                promedio = float(serie.mean())
                desv = float(serie.std(ddof=1)) if n_validos > 1 else 0.0
                minimo = float(serie.min())
                mediana = float(serie.median())
                maximo = float(serie.max())
            else:
                promedio = desv = minimo = mediana = maximo = np.nan

            filas.append(
                {
                    "estrategia_chunking": est,
                    "metrica": col,
                    "metrica_label": etiqueta,
                    "n_evaluaciones": int(sub.shape[0]),
                    "n_validos": n_validos,
                    "n_nulos": n_nulos,
                    "promedio": round(promedio, 4) if pd.notna(promedio) else np.nan,
                    "desviacion_std": round(desv, 4) if pd.notna(desv) else np.nan,
                    "minimo": round(minimo, 4) if pd.notna(minimo) else np.nan,
                    "mediana": round(mediana, 4) if pd.notna(mediana) else np.nan,
                    "maximo": round(maximo, 4) if pd.notna(maximo) else np.nan,
                }
            )
    return pd.DataFrame(filas)


def _fmt_num(val: Any) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.4f}"


def construir_markdown(
    df_eval: pd.DataFrame,
    df_resumen: pd.DataFrame,
    df_chunks: pd.DataFrame,
    reports_dir: Path,
) -> str:
    """Construye el reporte Markdown listo para trasladar al informe final."""
    generado_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    modelos_llm = sorted(df_eval["modelo_llm"].dropna().unique().tolist())
    modelos_eval = sorted(df_eval["modelo_evaluador"].dropna().unique().tolist())

    lineas: list[str] = [
        "# Resumen del Experimento Comparativo de Chunking (RAGAS)",
        "",
        f"- **Fuente:** Neon PostgreSQL (`evaluaciones` JOIN `consultas` JOIN `preguntas`)",
        f"- **Fecha de generación:** {generado_utc}",
        f"- **Total evaluaciones registradas:** {len(df_eval)}",
        f"- **Modelo(s) generador(es):** {', '.join(modelos_llm) if modelos_llm else 'N/A'}",
        f"- **Modelo(s) evaluador(es):** {', '.join(modelos_eval) if modelos_eval else 'N/A'}",
        "",
        "## 1. Estadísticos por estrategia y métrica RAGAS",
        "",
        "| Estrategia | Métrica | Válidos | Nulos | Promedio | Desv. Est. | Mínimo | Mediana | Máximo |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for _, r in df_resumen.iterrows():
        lineas.append(
            f"| `{r['estrategia_chunking']}` | {r['metrica_label']} | "
            f"{int(r['n_validos'])} | {int(r['n_nulos'])} | "
            f"{_fmt_num(r['promedio'])} | {_fmt_num(r['desviacion_std'])} | "
            f"{_fmt_num(r['minimo'])} | {_fmt_num(r['mediana'])} | {_fmt_num(r['maximo'])} |"
        )

    # Tabla compacta promedio +/- desv por estrategia
    lineas.extend(
        [
            "",
            "## 2. Tabla comparativa compacta (Promedio ± DE)",
            "",
            "| Estrategia | Evaluaciones | Faithfulness | Answer Relevancy | Context Recall | Promedio Global | Similitud Media |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    estrategias_presentes = [
        e for e in ESTRATEGIAS_VALIDAS if e in set(df_eval["estrategia_chunking"])
    ]
    for est in estrategias_presentes:
        sub = df_eval[df_eval["estrategia_chunking"] == est]
        celdas: dict[str, str] = {}
        proms: list[float] = []
        for col, _ in METRICAS_INFO:
            s = sub[col].dropna()
            if len(s) > 0:
                m = float(s.mean())
                sd = float(s.std(ddof=1)) if len(s) > 1 else 0.0
                celdas[col] = f"{m:.4f} ± {sd:.4f}"
                proms.append(m)
            else:
                celdas[col] = "N/A"
        global_avg = f"{float(np.mean(proms)):.4f}" if proms else "N/A"
        sim_s = sub["similitud_promedio"].dropna()
        sim_str = f"{float(sim_s.mean()):.4f}" if len(sim_s) > 0 else "N/A"
        lineas.append(
            f"| `{est}` | {len(sub)} | {celdas['faithfulness']} | "
            f"{celdas['answer_relevancy']} | {celdas['context_recall']} | "
            f"{global_avg} | {sim_str} |"
        )

    # Desglose por tipo de pregunta
    if "tipo_consulta" in df_eval.columns and df_eval["tipo_consulta"].nunique() > 0:
        lineas.extend(
            [
                "",
                "## 3. Desglose por tipo de pregunta",
                "",
                "| Tipo de consulta | Estrategia | N | Faithfulness | Answer Relevancy | Context Recall |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for tipo in sorted(df_eval["tipo_consulta"].unique()):
            for est in estrategias_presentes:
                sub = df_eval[
                    (df_eval["tipo_consulta"] == tipo)
                    & (df_eval["estrategia_chunking"] == est)
                ]
                if sub.empty:
                    continue
                lineas.append(
                    f"| `{tipo}` | `{est}` | {len(sub)} | "
                    f"{_fmt_num(sub['faithfulness'].mean())} | "
                    f"{_fmt_num(sub['answer_relevancy'].mean())} | "
                    f"{_fmt_num(sub['context_recall'].mean())} |"
                )

    # Inventario de chunks en Neon
    if not df_chunks.empty:
        lineas.extend(
            [
                "",
                "## 4. Inventario de fragmentos en `embeddings_texto`",
                "",
                "| Estrategia | Total fragmentos | Documentos cubiertos | Longitud media (caracteres) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for _, r in df_chunks.iterrows():
            lineas.append(
                f"| `{r['estrategia_chunking']}` | {int(r['total_chunks'])} | "
                f"{int(r['documentos_cubiertos'])} | {r['longitud_media_chars']} |"
            )

    # Telemetria local si existe
    telemetria_path = reports_dir / "telemetria_experimento.jsonl"
    if telemetria_path.exists():
        registros = [
            json.loads(line)
            for line in telemetria_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if registros:
            df_tel = pd.DataFrame(registros)
            lineas.extend(
                [
                    "",
                    "## 5. Latencias registradas (recuperación vs generación)",
                    "",
                    "| Estrategia | Recuperación media (ms) | Generación media (ms) |",
                    "| --- | ---: | ---: |",
                ]
            )
            for est in estrategias_presentes:
                sub_t = df_tel[df_tel["estrategia_chunking"] == est]
                if sub_t.empty:
                    continue
                rec_m = pd.to_numeric(sub_t.get("tiempo_recuperacion_ms"), errors="coerce").mean()
                gen_m = pd.to_numeric(sub_t.get("tiempo_generacion_ms"), errors="coerce").mean()
                rec_str = f"{rec_m:.1f}" if pd.notna(rec_m) else "N/A"
                gen_str = f"{gen_m:.1f}" if pd.notna(gen_m) else "N/A"
                lineas.append(f"| `{est}` | {rec_str} | {gen_str} |")

    lineas.extend(
        [
            "",
            "## 6. Gráficas generadas",
            "",
            "- `grafica_barras_metricas.png`: Comparación de promedios por métrica y estrategia (±1 desviación estándar).",
            "- `grafica_boxplot_metricas.png`: Distribución (boxplots) de puntajes RAGAS por estrategia.",
            "",
        ]
    )
    return "\n".join(lineas)


def generar_grafica_barras(df_resumen: pd.DataFrame, salida_png: Path) -> None:
    """Genera grafica de barras agrupadas por metrica y estrategia con barras de error."""
    estrategias = [
        e for e in ESTRATEGIAS_VALIDAS if e in set(df_resumen["estrategia_chunking"])
    ]
    metricas = [m[0] for m in METRICAS_INFO]
    etiquetas_m = [m[1] for m in METRICAS_INFO]

    x = np.arange(len(metricas))
    n_est = max(1, len(estrategias))
    width = 0.72 / n_est

    fig, ax = plt.subplots(figsize=(9.5, 5.4), dpi=300)
    for i, est in enumerate(estrategias):
        medias: list[float] = []
        errores: list[float] = []
        for col in metricas:
            fila = df_resumen[
                (df_resumen["estrategia_chunking"] == est)
                & (df_resumen["metrica"] == col)
            ]
            if not fila.empty and pd.notna(fila.iloc[0]["promedio"]):
                medias.append(float(fila.iloc[0]["promedio"]))
                sd = fila.iloc[0]["desviacion_std"]
                errores.append(float(sd) if pd.notna(sd) else 0.0)
            else:
                medias.append(0.0)
                errores.append(0.0)

        offset = (i - (n_est - 1) / 2.0) * width
        barras = ax.bar(
            x + offset,
            medias,
            width=width * 0.92,
            yerr=errores,
            capsize=4,
            label=ETIQUETAS_ESTRATEGIA.get(est, est),
            color=COLORES_ESTRATEGIA.get(est, "#555555"),
            edgecolor="#222222",
            linewidth=0.6,
            alpha=0.92,
            error_kw={"elinewidth": 1.0, "ecolor": "#333333"},
        )
        for rect, media, err in zip(barras, medias, errores):
            y_pos = min(1.06, media + err + 0.025)
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                y_pos,
                f"{media:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#1F2937",
            )

    ax.set_title(
        "Comparación de Estrategias de Chunking — Métricas RAGAS (Promedio ± DE)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.set_ylabel("Puntaje RAGAS (0.0 – 1.0)", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas_m, fontsize=10.5)
    ax.set_ylim(0.0, 1.12)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Estrategia de chunking", frameon=True, loc="upper right")

    fig.tight_layout()
    fig.savefig(salida_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generar_grafica_boxplot(df_eval: pd.DataFrame, salida_png: Path) -> None:
    """Genera boxplots de distribucion por metrica comparando las estrategias."""
    estrategias = [
        e for e in ESTRATEGIAS_VALIDAS if e in set(df_eval["estrategia_chunking"])
    ]
    etiquetas_est = [ETIQUETAS_ESTRATEGIA.get(e, e) for e in estrategias]
    colores = [COLORES_ESTRATEGIA.get(e, "#555555") for e in estrategias]

    fig, axes = plt.subplots(1, len(METRICAS_INFO), figsize=(12.5, 4.8), dpi=300, sharey=True)
    if len(METRICAS_INFO) == 1:
        axes = [axes]

    rng = np.random.default_rng(42)

    for ax, (col, titulo) in zip(axes, METRICAS_INFO):
        datos_por_est = [
            df_eval[df_eval["estrategia_chunking"] == est][col].dropna().to_numpy(dtype=float)
            for est in estrategias
        ]
        bp = ax.boxplot(
            datos_por_est,
            patch_artist=True,
            tick_labels=etiquetas_est,
            widths=0.52,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "#FFFFFF",
                "markeredgecolor": "#111827",
                "markersize": 5,
            },
            medianprops={"color": "#111827", "linewidth": 1.6},
            whiskerprops={"color": "#4B5563", "linewidth": 1.0},
            capprops={"color": "#4B5563", "linewidth": 1.0},
        )
        for patch, color in zip(bp["boxes"], colores):
            patch.set_facecolor(color)
            patch.set_alpha(0.68)
            patch.set_edgecolor("#1F2937")

        # Superponer puntos individuales con jitter ligero para transparencia estadistica
        for pos, vals in enumerate(datos_por_est, start=1):
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(
                np.full(len(vals), pos, dtype=float) + jitter,
                vals,
                s=18,
                color="#111827",
                alpha=0.55,
                zorder=3,
            )

        ax.set_title(titulo, fontsize=11, fontweight="bold")
        ax.set_ylim(-0.05, 1.08)
        ax.yaxis.grid(True, linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", rotation=12)

    axes[0].set_ylabel("Puntaje RAGAS (0.0 – 1.0)", fontsize=10.5)
    fig.suptitle(
        "Distribución de Métricas RAGAS por Estrategia de Chunking",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(salida_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generar_reporte(output_dir: Path | None = None) -> dict[str, Path]:
    """Lee resultados reales desde Neon y genera CSV, Markdown y graficas PNG."""
    reports_dir = output_dir or (PROJECT_ROOT / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    df_eval, df_chunks = cargar_evaluaciones_neon()
    if df_eval.empty:
        raise RuntimeError(
            "La tabla 'evaluaciones' en Neon no contiene registros todavia. "
            "Ejecuta primero: python -m src.evaluacion.correr_experimento"
        )

    df_resumen = calcular_resumen(df_eval)

    ruta_detalle = reports_dir / "detalle_evaluaciones.csv"
    ruta_csv = reports_dir / "resumen_estrategias.csv"
    ruta_md = reports_dir / "resumen_estrategias.md"
    ruta_barras = reports_dir / "grafica_barras_metricas.png"
    ruta_boxplot = reports_dir / "grafica_boxplot_metricas.png"

    df_eval.to_csv(ruta_detalle, index=False, encoding="utf-8")
    df_resumen.to_csv(ruta_csv, index=False, encoding="utf-8")
    md_texto = construir_markdown(df_eval, df_resumen, df_chunks, reports_dir)
    ruta_md.write_text(md_texto, encoding="utf-8")

    generar_grafica_barras(df_resumen, ruta_barras)
    generar_grafica_boxplot(df_eval, ruta_boxplot)

    print("=== Reporte generado correctamente desde Neon ===")
    print(f"Evaluaciones procesadas : {len(df_eval)}")
    print(f"Detalle CSV             : {ruta_detalle}")
    print(f"Resumen CSV             : {ruta_csv}")
    print(f"Resumen Markdown        : {ruta_md}")
    print(f"Grafica barras          : {ruta_barras}")
    print(f"Grafica boxplot         : {ruta_boxplot}")

    return {
        "detalle_csv": ruta_detalle,
        "resumen_csv": ruta_csv,
        "resumen_md": ruta_md,
        "grafica_barras": ruta_barras,
        "grafica_boxplot": ruta_boxplot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Genera tablas CSV/MD y graficas matplotlib desde la tabla 'evaluaciones' de Neon."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Carpeta destino para los archivos generados (por defecto pj_bases_datos/reports).",
    )
    args = parser.parse_args()
    generar_reporte(output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
