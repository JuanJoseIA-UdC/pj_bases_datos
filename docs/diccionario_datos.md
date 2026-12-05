# Diccionario de datos — Entrega 2, Fase 0

Universidad de Caldas · Bases de Datos Relacionales

Sistema híbrido relacional-vectorial para gestión y consulta inteligente de evidencias forenses físicas y digitales.

Fuente: `sql/schema.sql` corregido y `sql/migracion_fase0.sql` (copias revisadas). Entorno reportado por el integrante: Neon, `neondb`, esquema `public`, PostgreSQL 18.7, pgvector 0.8.6.

**Convenciones:** PK = clave primaria; FK = clave foránea; UQ = unicidad; NN = NOT NULL. “Sí” en Nulo significa que el SQL admite NULL. Los UUID de las PK individuales se generan por defecto. Las restricciones de tabla se presentan por separado.

## 1. `funcionarios`

Identifica a las personas que intervienen en el sistema.
**Claves candidatas adicionales a la PK:** documento_identidad; correo_institucional.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `documento_identidad` | `VARCHAR(20)` | No | UQ | — | Identificación ficticia |
| `nombre_completo` | `VARCHAR(120)` | No | — | — | Nombre del funcionario |
| `rol` | `VARCHAR(50)` | No | — | — | Rol operativo |
| `institucion` | `VARCHAR(80)` | No | — | — | Institución |
| `correo_institucional` | `VARCHAR(100)` | No | UQ | — | Correo institucional ficticio |

**Restricciones adicionales:**
- `CHECK (rol IN ('investigador', 'custodio', 'perito', 'administrador', 'fiscal'))`

## 2. `expedientes_judiciales`
Agrupa la información de un caso simulado.
**Claves candidatas adicionales a la PK:** codigo_radicado.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `fiscal_asignado_id` | `UUID` | No | FK → `funcionarios(id)` | — | Fiscal asignado |
| `delito_investigado` | `VARCHAR(100)` | No | — | — | Delito o caso investigado |
| `codigo_radicado` | `VARCHAR(30)` | No | UQ | — | Código único del expediente |
| `fecha_apertura` | `TIMESTAMPTZ` | No | — | — | Fecha de apertura |
| `estado` | `VARCHAR(30)` | No | — | — | Estado del expediente |

## 3. `evidencias`
Registra evidencias y su genealogía de submuestras.
**Claves candidatas adicionales a la PK:** codigo_rotulo.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `expediente_id` | `UUID` | No | FK → `expedientes_judiciales(id)` | — | Expediente de pertenencia |
| `evidencia_padre_id` | `UUID` | Sí | FK → `evidencias(id)` | — | Evidencia de origen |
| `recolector_id` | `UUID` | No | FK → `funcionarios(id)` | — | Funcionario recolector |
| `custodio_inicial_id` | `UUID` | No | FK → `funcionarios(id)` | — | Primer custodio |
| `codigo_rotulo` | `VARCHAR(30)` | No | UQ | — | Rótulo único |
| `tipo_evidencia` | `VARCHAR(50)` | No | — | — | Clase de evidencia |
| `descripcion_macroscopica` | `TEXT` | No | — | — | Descripción del objeto |
| `lugar_fijacion` | `VARCHAR(200)` | No | — | — | Lugar del hallazgo |
| `fecha_hora_hallazgo` | `TIMESTAMPTZ` | No | — | — | Momento del hallazgo |
| `estado` | `VARCHAR(30)` | No | — | — | Estado de evidencia |

**Restricciones adicionales:**
- `CONSTRAINT chk_evidencia_no_autopadre CHECK (evidencia_padre_id IS DISTINCT FROM id)`

## 4. `embalajes`
Registra los recipientes y precintos de una evidencia.
**Claves candidatas adicionales a la PK:** numero_precinto.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `evidencia_id` | `UUID` | No | FK → `evidencias(id)` | — | Evidencia embalada |
| `tipo_recipiente` | `VARCHAR(50)` | No | — | — | Tipo de recipiente |
| `numero_precinto` | `VARCHAR(50)` | No | UQ | — | Identificador único del precinto |
| `estado_precinto` | `VARCHAR(50)` | No | — | — | Estado registrado del precinto |
| `fecha_sellado` | `TIMESTAMPTZ` | No | — | — | Momento de sellado |

**Restricciones adicionales:**
- El trigger `trg_proteger_evidencia_embalaje` impide modificar `id` o `evidencia_id`; un reembalaje se representa con otra fila. El número de precinto y la fecha de sellado no quedan protegidos por esta regla de F05.

## 5. `transferencias_custodia`
Historial de entrega y recepción de evidencias. La evidencia se deriva mediante `embalajes.evidencia_id` y no se almacena de nuevo en esta tabla (corrección F05).
**Claves candidatas adicionales a la PK:** —.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `embalaje_id` | `UUID` | No | FK → `embalajes(id)` | — | Embalaje utilizado |
| `funcionario_entrega_id` | `UUID` | No | FK → `funcionarios(id)` | — | Custodio que entrega |
| `funcionario_recibe_id` | `UUID` | No | FK → `funcionarios(id)` | — | Funcionario receptor |
| `fecha_hora` | `TIMESTAMPTZ` | No | — | `clock_timestamp()` | Momento de transferencia |
| `motivo_traslado` | `VARCHAR(150)` | No | — | — | Motivo del traslado |
| `condicion_embalaje` | `VARCHAR(50)` | No | — | — | Condición observada |
| `observaciones` | `TEXT` | Sí | — | — | Notas adicionales |

**Restricciones adicionales:**
- `embalaje_id` referencia obligatoriamente `embalajes(id)`. La inmutabilidad del origen del embalaje preserva la evidencia histórica sin FK compuesta redundante.
- `CONSTRAINT chk_funcionarios_distintos CHECK (funcionario_entrega_id <> funcionario_recibe_id)`

## 6. `peritajes`
Registra análisis técnicos de un expediente.
**Claves candidatas adicionales a la PK:** numero_dictamen.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `expediente_id` | `UUID` | No | FK → `expedientes_judiciales(id)` | — | Expediente analizado |
| `perito_id` | `UUID` | No | FK → `funcionarios(id)` | — | Funcionario perito |
| `numero_dictamen` | `VARCHAR(30)` | No | UQ | — | Código único del dictamen |
| `disciplina` | `VARCHAR(50)` | No | — | — | Especialidad pericial |
| `metodologia_aplicada` | `TEXT` | Sí | — | — | Método empleado |
| `analisis_tecnico` | `TEXT` | Sí | — | — | Análisis |
| `conclusiones` | `TEXT` | Sí | — | — | Conclusiones |
| `fecha_emision` | `TIMESTAMPTZ` | Sí | — | — | Momento de emisión |

## 7. `evidencias_analizadas`
Resuelve la relación N:M entre evidencias y peritajes.
**Claves candidatas adicionales a la PK:** —.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `evidencia_id` | `UUID` | No | PK compuesta, FK → `evidencias(id)` | — | Evidencia analizada |
| `peritaje_id` | `UUID` | No | PK compuesta, FK → `peritajes(id)` | — | Peritaje asociado |

**Restricciones adicionales:**
- `CONSTRAINT pk_evidencias_analizadas PRIMARY KEY (evidencia_id, peritaje_id)`

## 8. `fotografias_evidencia`
Registra imágenes de evidencias, opcionalmente asociadas a un peritaje.
**Claves candidatas adicionales a la PK:** codigo_foto.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `evidencia_id` | `UUID` | No | FK → `evidencias(id)` | — | Evidencia fotografiada |
| `peritaje_id` | `UUID` | Sí | FK compuesta (ver abajo) | — | Peritaje que analiza la evidencia |
| `codigo_foto` | `VARCHAR(30)` | No | UQ | — | Código único de foto |
| `tipo_encuadre` | `VARCHAR(50)` | No | — | — | Tipo de encuadre |
| `descripcion_tecnica` | `TEXT` | Sí | — | — | Descripción de la imagen |
| `url_almacenamiento` | `VARCHAR(255)` | No | — | — | Ruta o URL de la imagen |
| `fecha_captura` | `TIMESTAMPTZ` | No | — | — | Momento de captura |

**Restricciones adicionales:**
- `CONSTRAINT fk_fotografia_evidencia_peritaje FOREIGN KEY (evidencia_id, peritaje_id) REFERENCES evidencias_analizadas (evidencia_id, peritaje_id)`

## 9. `documentos_forenses`
Almacena documentos de expediente o peritaje.
**Claves candidatas adicionales a la PK:** —.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `expediente_id` | `UUID` | Sí | FK → `expedientes_judiciales(id)` | — | Origen directo en expediente |
| `peritaje_id` | `UUID` | Sí | FK → `peritajes(id)` | — | Origen directo en peritaje |
| `titulo` | `VARCHAR(200)` | No | — | — | Título |
| `tipo_documento` | `VARCHAR(50)` | No | — | — | Clase documental |
| `idioma` | `VARCHAR(10)` | No | — | `'es'` | Idioma |
| `fecha_documento` | `TIMESTAMPTZ` | No | — | — | Fecha del documento |
| `ruta_archivo` | `VARCHAR(255)` | Sí | — | — | Ruta del archivo |
| `contenido_texto` | `TEXT` | No | — | — | Texto completo |

**Restricciones adicionales:**
- `CONSTRAINT chk_documento_origen_xor CHECK (num_nonnulls(expediente_id, peritaje_id) = 1)`

## 10. `embeddings_texto`
Almacena fragmentos y sus representaciones vectoriales.
**Claves candidatas adicionales a la PK:** (documento_id, estrategia_chunking, chunk_index).

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `documento_id` | `UUID` | No | FK → `documentos_forenses(id)` | — | Documento fuente |
| `estrategia_chunking` | `VARCHAR(20)` | No | — | — | Estrategia de fragmentación |
| `chunk_index` | `INTEGER` | No | — | — | Posición del fragmento desde cero |
| `chunk_texto` | `TEXT` | No | — | — | Contenido del fragmento |
| `metadata` | `JSONB` | No | — | `'{}'::jsonb` | Metadatos complementarios |
| `embedding` | `VECTOR(384)` | No | — | — | Vector textual |
| `modelo_vectorizador` | `VARCHAR(100)` | No | — | — | Nombre del modelo de texto |

**Restricciones adicionales:**
- `CONSTRAINT chk_chunking_texto CHECK (estrategia_chunking IN ('fixed_size', 'sentence_aware', 'semantic'))`
- `CONSTRAINT chk_chunk_index CHECK (chunk_index >= 0)`
- `CONSTRAINT chk_metadata_texto_objeto CHECK (jsonb_typeof(metadata) = 'object')`
- `CONSTRAINT uq_fragmento_estrategia UNIQUE (documento_id, estrategia_chunking, chunk_index)`

## 11. `embeddings_imagen`
Almacena vectores calculados sobre los píxeles de fotografías.
**Claves candidatas adicionales a la PK:** (fotografia_id, modelo_vectorizador).

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `fotografia_id` | `UUID` | No | FK → `fotografias_evidencia(id)` | — | Fotografía fuente |
| `modelo_vectorizador` | `VARCHAR(80)` | No | — | — | Nombre del modelo visual |
| `metadata` | `JSONB` | No | — | `'{}'::jsonb` | Metadatos complementarios |
| `embedding` | `VECTOR(512)` | No | — | — | Vector visual |

**Restricciones adicionales:**
- `CONSTRAINT chk_metadata_imagen_objeto CHECK (jsonb_typeof(metadata) = 'object')`
- `CONSTRAINT uq_fotografia_modelo UNIQUE (fotografia_id, modelo_vectorizador)`

## 12. `preguntas`
Almacena preguntas reutilizables y respuestas esperadas.
**Claves candidatas adicionales a la PK:** —.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `texto_pregunta` | `TEXT` | No | — | — | Texto de la pregunta |
| `ground_truth` | `TEXT` | No | — | — | Respuesta correcta de referencia |
| `embedding_texto` | `VECTOR(384)` | Sí | — | — | Vector de pregunta MiniLM |
| `embedding_clip` | `VECTOR(512)` | Sí | — | — | Vector textual de pregunta CLIP |
| `expediente_id` | `UUID` | Sí | FK → `expedientes_judiciales(id)` | — | Expediente de referencia |

**Restricciones adicionales:**
- `CONSTRAINT chk_pregunta_texto_no_vacio CHECK (btrim(texto_pregunta) <> '')`
- `CONSTRAINT chk_ground_truth_no_vacio CHECK (btrim(ground_truth) <> '')`

## 13. `consultas`
Registra una ejecución RAG de una pregunta.
**Claves candidatas adicionales a la PK:** —.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `funcionario_id` | `UUID` | No | FK → `funcionarios(id)` | — | Funcionario que consulta |
| `expediente_id` | `UUID` | Sí | FK → `expedientes_judiciales(id)` | — | Filtro de expediente aplicado |
| `pregunta_id` | `UUID` | No | FK → `preguntas(id)` | — | Pregunta reutilizada |
| `fecha_hora` | `TIMESTAMPTZ` | No | — | `clock_timestamp()` | Momento de ejecución |
| `estrategia_chunking` | `VARCHAR(20)` | No | — | — | Estrategia evaluada |
| `respuesta_generada` | `TEXT` | Sí | — | — | Respuesta del RAG |
| `modelo_llm` | `VARCHAR(100)` | Sí | — | — | Modelo generador |

**Restricciones adicionales:**
- `CONSTRAINT chk_estrategia_consulta CHECK (estrategia_chunking IN ('fixed_size', 'sentence_aware', 'semantic'))`

## 14. `resultados_recuperacion`
Registra cada ítem recuperado y su posición.
**Claves candidatas adicionales a la PK:** (consulta_id, posicion).

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `consulta_id` | `UUID` | No | FK → `consultas(id)` | — | Ejecución de origen |
| `embedding_texto_id` | `UUID` | Sí | FK → `embeddings_texto(id)` | — | Fragmento recuperado |
| `embedding_imagen_id` | `UUID` | Sí | FK → `embeddings_imagen(id)` | — | Imagen recuperada |
| `score_similitud` | `DOUBLE PRECISION` | No | — | — | Similitud coseno |
| `posicion` | `INTEGER` | No | — | — | Posición en el resultado |

**Restricciones adicionales:**
- `CONSTRAINT chk_resultado_tipo_xor CHECK (num_nonnulls(embedding_texto_id, embedding_imagen_id) = 1)`
- `CONSTRAINT chk_posicion_positiva CHECK (posicion > 0)`
- `CONSTRAINT chk_similitud_coseno CHECK (score_similitud BETWEEN -1.0 AND 1.0)`
- `CONSTRAINT uq_resultado_posicion UNIQUE (consulta_id, posicion)`

## 15. `evaluaciones`
Almacena hasta una evaluación por ejecución.
**Claves candidatas adicionales a la PK:** consulta_id.

| Atributo | Tipo | Nulo | Clave / referencia | Predeterminado | Descripción |
|---|---|---|---|---|---|
| `id` | `UUID` | No | PK | `gen_random_uuid()` | Identificador único de la fila |
| `consulta_id` | `UUID` | No | UQ, FK → `consultas(id)` | — | Ejecución evaluada |
| `faithfulness` | `DOUBLE PRECISION` | Sí | — | — | Fidelidad al contexto |
| `answer_relevancy` | `DOUBLE PRECISION` | Sí | — | — | Relevancia de respuesta |
| `context_recall` | `DOUBLE PRECISION` | Sí | — | — | Cobertura de contexto |
| `modelo_evaluador` | `VARCHAR(100)` | No | — | — | Identificador del evaluador |
| `fecha_evaluacion` | `TIMESTAMPTZ` | No | — | `clock_timestamp()` | Fecha de evaluación |

**Restricciones adicionales:**
- `CONSTRAINT chk_faithfulness CHECK (faithfulness BETWEEN 0.0 AND 1.0)`
- `CONSTRAINT chk_answer_relevancy CHECK (answer_relevancy BETWEEN 0.0 AND 1.0)`
- `CONSTRAINT chk_context_recall CHECK (context_recall BETWEEN 0.0 AND 1.0)`

## Reglas de negocio (triggers)
| Trigger | Evento | Regla |
|---|---|---|
| `trg_validar_padre_evidencia` | BEFORE INSERT en evidencias | Padre existente, distinto de sí mismo y del mismo expediente. |
| `trg_proteger_identidad_evidencia` | BEFORE UPDATE en evidencias | Protege ID, expediente, padre, recolector, custodio inicial, rótulo y fecha de hallazgo. |
| `trg_proteger_evidencia_embalaje` | BEFORE UPDATE en embalajes | Impide cambiar ID o evidencia de origen, conservando la interpretación del historial normalizado. |
| `trg_validar_transferencia_custodia` | BEFORE INSERT en transferencias | Bloquea la fila de evidencia; valida embalaje, custodio vigente y cronología. |
| `trg_transferencias_append_only` | BEFORE UPDATE OR DELETE en transferencias | Rechaza modificaciones y eliminaciones de filas del historial. |
| `trg_verificar_evidencias_analizadas` | BEFORE INSERT OR UPDATE en evidencias_analizadas | Evidencia y peritaje deben pertenecer al mismo expediente. |
| `trg_proteger_expediente_peritaje` | BEFORE UPDATE en peritajes | Impide cambiar el expediente de un peritaje. |

## Índices explícitos
El esquema define 16 índices explícitos (14 relacionales y 2 HNSW). Además existen índices implícitos asociados a claves primarias y restricciones UNIQUE.
| Índice | Tabla y columnas |
|---|---|
| `idx_evidencias_expediente` | `evidencias(expediente_id)` |
| `idx_evidencias_padre` | `evidencias(evidencia_padre_id)` |
| `idx_evidencias_custodio_inicial` | `evidencias(custodio_inicial_id)` |
| `idx_embalajes_evidencia` | `embalajes(evidencia_id)` |
| `idx_transferencias_embalaje_fecha` | `transferencias_custodia(embalaje_id, fecha_hora DESC)` |
| `idx_consultas_pregunta` | `consultas(pregunta_id)` |
| `idx_peritajes_expediente` | `peritajes(expediente_id)` |
| `idx_evidencias_analizadas_peritaje` | `evidencias_analizadas(peritaje_id)` |
| `idx_fotografias_evidencia` | `fotografias_evidencia(evidencia_id)` |
| `idx_documentos_expediente` | `documentos_forenses(expediente_id)` |
| `idx_documentos_peritaje` | `documentos_forenses(peritaje_id)` |
| `idx_emb_texto_documento` | `embeddings_texto(documento_id)` |
| `idx_consultas_funcionario_fecha` | `consultas(funcionario_id, fecha_hora DESC)` |
| `idx_resultados_consulta` | `resultados_recuperacion(consulta_id)` |
| `idx_emb_texto_hnsw` | `embeddings_texto USING hnsw (embedding vector_cosine_ops)` |
| `idx_emb_imagen_hnsw` | `embeddings_imagen USING hnsw (embedding vector_cosine_ops)` |

## Convenciones y límites de la implementación
- Estrategias válidas: `fixed_size`, `sentence_aware`, `semantic` (sin guiones medios).
- Modelo textual previsto: `paraphrase-multilingual-MiniLM-L12-v2`, 384 dimensiones; modelo visual previsto: CLIP ViT-B/32, 512 dimensiones. Los nombres concretos y revisiones se deben fijar en el protocolo. Las dimensiones no certifican por sí solas la compatibilidad de modelos.
- La tabla `preguntas` no tiene columnas de nombre de modelo: se presupone una configuración fija para el experimento. No hay tabla independiente `query_embeddings`.
- La respuesta de referencia y el texto son obligatorios y no pueden estar vacíos. Los vectores pueden estar pendientes de generación.
- El SQL no impone que el expediente de referencia de la pregunta coincida con el filtro de ejecución, ni que la estrategia del resultado textual coincida con la estrategia de la consulta. El pipeline debe mantener esas condiciones cuando correspondan.
- El SQL no exige que el sellado sea anterior a la transferencia. El corpus debe respetar esa cronología; no se afirma que el trigger ya la valide.
- No existen columnas de etiquetas de fotografías, relación directa foto-documento, ni tipo_consulta de preguntas. Se debe acordar su tratamiento con el responsable del seed antes de producir el corpus.
- No se afirma que el SQL aplique permisos por rol o que implemente rectificaciones del historial. Los datos de prueba y el corpus deben ser ficticios.
