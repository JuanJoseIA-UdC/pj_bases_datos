# Sistema Híbrido Relacional-Vectorial para Evidencias Forenses (RAG)

Proyecto final de Bases de Datos Relacionales, Universidad de Caldas.  
Dominio: gestión de expedientes judiciales, cadena de custodia de evidencias forenses físicas y digitales (datos ficticios) y recuperación aumentada por generación (RAG) con evaluación RAGAS.

## Entorno y arquitectura

El sistema opera sobre **Neon Serverless PostgreSQL** con la extensión **pgvector** habilitada de forma nativa:
- **Motor:** PostgreSQL 16 (Neon Cloud — AWS)
- **Extensión vectorial:** `pgvector` (`VECTOR(384)` para texto y `VECTOR(512)` para imágenes)
- **Embeddings de texto (español):** `paraphrase-multilingual-MiniLM-L12-v2` (384 dims)
- **Embeddings multimodales (imagen / texto-imagen):** `CLIP ViT-B/32` (512 dims)
- **LLM generador (RAG):** Groq API (`llama-3.1-8b-instant`, `temperature = 0.0`)

## Contenido del repositorio

`pj_bases_datos/` es la raíz del repositorio: contiene `.git/`, este README,
`.gitignore`, `requirements.txt`, `.env.example` y las carpetas `data/`, `docs/`,
`scripts/`, `sql/` y `src/`. No se necesita una carpeta contenedora adicional.
Las rutas `data/parte1/...` y `data/parte2/...` del corpus son relativas a esta raíz.

| Archivo / Carpeta | Propósito |
|---|---|
| `.env.example` | Plantilla de variables de entorno (`DATABASE_URL` y `GROQ_API_KEY`), sin credenciales reales. |
| `requirements.txt` | Dependencias de Python para carga relacional, embeddings, pipeline RAG y evaluación RAGAS. |
| `sql/schema.sql` | DDL de 15 tablas (incluye `preguntas` con `ground_truth`), restricciones, triggers de custodia e integridad y dos índices HNSW coseno. |
| `sql/pruebas_schema.sql` | Casos válidos e inválidos con datos ficticios y `ROLLBACK`. |
| `scripts/validar_entrega.ps1` | Aplicación del esquema y ejecución de pruebas de integridad en Neon desde PowerShell. |
| `scripts/00_seed_relacional.py` | Prevalidación local y carga estrictamente idempotente; rechaza diferencias y concilia los 305 registros antes de confirmar. |
| `sql/migracion_f05_3fn.sql` | Migración del esquema anterior de 15 tablas para derivar la evidencia desde el embalaje en transferencias, conservando el historial. |
| `data/` | Corpus ficticio dividido en `parte1/` y `parte2/` (expedientes, documentos `.txt`, fotografías y preguntas de evaluación). |
| `docs/protocolo.md` | Protocolo experimental fijo para la comparación de estrategias de chunking (`fixed-size`, `sentence-aware`, `semantic`). |

## Configuración inicial

Requisitos: Python 3.10 o posterior, cliente `psql` (opcional para scripts SQL) y acceso a una base de datos en **Neon Serverless** con `pgvector`.

1. Clonar el repositorio en una carpeta llamada `pj_bases_datos`, entrar en esa raíz (donde está este README) y crear el archivo `.env` a partir de la plantilla:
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

   En Git Bash, activar el entorno con `source .venv/Scripts/activate`.
   Si se cambia la ubicación del proyecto, recrear `.venv` en la nueva raíz
   e instalar las dependencias; no reutilizar sus ejecutables desde la ruta anterior.

3. Para una base nueva y vacía, ejecutar `sql/schema.sql` con `psql -X -v ON_ERROR_STOP=1` o desde el SQL Editor de Neon. Para una base existente, seguir la sección de migración antes de usar el cargador actualizado.

4. Prevalidar el corpus completo antes de cualquier conexión (no requiere dependencias de red ni lee `.env`):
   ```powershell
   python scripts/00_seed_relacional.py --validate-only
   ```

5. El comando de carga sin `--apply` prueba y revierte la transacción:
   ```powershell
   python scripts/00_seed_relacional.py
   ```
   Para persistir los datos se requiere añadir explícitamente `--apply`, después de validar el destino y el esquema. Ambos corpus y los TXT se leen en una instantánea antes de abrir la conexión. Cada registro existente debe coincidir en todos sus atributos relacionales; las discrepancias producen error y `ROLLBACK`, sin actualizaciones automáticas.

   El cargador requiere una base dedicada al corpus: comprueba los diez conteos acordados (305 registros) y rechaza sobrantes, sin borrarlos. Durante la transacción bloquea escrituras en esas diez tablas para mantener estable la verificación y la conciliación. Los embeddings, consultas y evaluaciones no forman parte de ese conteo ni se sobrescriben.

### Custodia en 3FN y actualización de bases existentes

En el esquema nuevo, `transferencias_custodia` conserva `embalaje_id` y obtiene la evidencia mediante `JOIN embalajes`. Ya no contiene `evidencia_id`. El origen del embalaje es inmutable y el custodio vigente se deriva de las transferencias de todos sus embalajes.

- Base nueva: usar el `sql/schema.sql` actual; no aplicar después la migración F05.
- Base con el esquema anterior de 15 tablas: preparar y probar `sql/migracion_f05_3fn.sql` en una copia desechable. Rechaza datos incoherentes y verifica la conservación de todos los eventos antes/después.
- Esquema histórico de 14 tablas vacío: la migración histórica `sql/migracion_fase0.sql` sigue siendo el primer paso; la migración F05 se aplica después. No sirve para migrar 14 tablas con datos.

Editar estos archivos no despliega la migración. El cargador actualizado necesita el esquema normalizado; no es compatible con una base que conserve la columna redundante obligatoria.

## Protocolo experimental

Los parámetros fijos del experimento de fragmentación (`fixed-size`, `sentence-aware` y `semantic`), el tope de 192 tokens por chunk, la recuperación (`top_k = 5`, `top_k_img = 2`) y las métricas de evaluación RAGAS están documentados en [`docs/protocolo.md`](docs/protocolo.md).

`.env` y `outputs/` están excluidos de Git para evitar exponer credenciales o artefactos locales.
