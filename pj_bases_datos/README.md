# Sistema Híbrido Relacional-Vectorial para Evidencias Forenses (RAG)

Proyecto final de Bases de Datos Relacionales, Universidad de Caldas.  
Dominio: gestión de expedientes judiciales, cadena de custodia de evidencias forenses físicas y digitales (datos ficticios) y recuperación aumentada por generación (RAG) con evaluación RAGAS.

## Entorno y arquitectura

El sistema opera sobre **Neon Serverless PostgreSQL** con la extensión **pgvector** habilitada de forma nativa:
- **Motor:** PostgreSQL 16 (Neon Cloud — AWS)
- **Extensión vectorial:** `pgvector` (`VECTOR(384)` para texto y `VECTOR(512)` para imágenes)
- **Embeddings de texto (español):** `intfloat/multilingual-e5-small` (384 dims, con prefijos `"passage: "` y `"query: "`)
- **Embeddings multimodales (imagen / texto-imagen):** `CLIP ViT-B/32` (512 dims)
- **LLM generador (RAG):** Groq API (`llama-3.1-8b-instant`, `temperature = 0.0`)

## Contenido del repositorio

| Archivo / Carpeta | Propósito |
|---|---|
| `.env.example` | Plantilla de variables de entorno (`DATABASE_URL` y `GROQ_API_KEY`), sin credenciales reales. |
| `requirements.txt` | Dependencias de Python para carga relacional, embeddings, pipeline RAG y evaluación RAGAS. |
| `sql/schema.sql` | DDL del esquema relacional y vectorial, restricciones, triggers de custodia e integridad y dos índices HNSW coseno. |
| `sql/pruebas_schema.sql` | Casos válidos e inválidos con datos ficticios y `ROLLBACK`. |
| `scripts/validar_entrega.ps1` | Aplicación del esquema y ejecución de pruebas de integridad en Neon desde PowerShell. |
| `scripts/00_seed_relacional.py` | Carga relacional idempotente en Neon a partir del corpus en `data/`. |
| `data/` | Corpus ficticio dividido en `parte1/` y `parte2/` (expedientes, documentos `.txt`, fotografías y preguntas de evaluación). |
| `docs/protocolo.md` | Protocolo experimental fijo para la comparación de estrategias de chunking (`fixed-size`, `sentence-aware`, `semantic`). |

## Configuración inicial

Requisitos: Python 3.10 o posterior, cliente `psql` (opcional para scripts SQL) y acceso a una base de datos en **Neon Serverless** con `pgvector`.

1. Clonar el repositorio, ubicarse en `pj_bases_datos/` y crear el archivo `.env` a partir de la plantilla:
   ```powershell
   Copy-Item .env.example .env
   ```
   Luego completar `DATABASE_URL` (conexión directa a Neon) y `GROQ_API_KEY` dentro de `.env`.

2. Crear un entorno virtual e instalar las dependencias de Python:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Validar el esquema SQL en Neon (requiere `psql` en el `PATH`):
   ```powershell
   .\scripts\validar_entrega.ps1
   ```

4. Ejecutar la carga relacional idempotente del corpus disponible en `data/`:
   ```powershell
   python scripts/00_seed_relacional.py
   ```

## Protocolo experimental

Los parámetros fijos del experimento de fragmentación (`fixed-size`, `sentence-aware` y `semantic`), el tope de 192 tokens por chunk, la recuperación (`top_k = 5`, `top_k_img = 2`) y las métricas de evaluación RAGAS están documentados en [`docs/protocolo.md`](docs/protocolo.md).

`.env` y `outputs/` están excluidos de Git para evitar exponer credenciales o artefactos locales.