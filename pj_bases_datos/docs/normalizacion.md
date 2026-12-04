# Justificación de normalización — Entrega 2

Universidad de Caldas · Bases de Datos Relacionales

## 1. Alcance y criterio

Este análisis toma como referencia el esquema corregido de 15 tablas. Las dependencias funcionales se deducen de las claves y de las reglas de negocio explícitas; no se consideran como reglas las coincidencias accidentales en datos de prueba. La notación X → Y significa que X determina funcionalmente Y.

## 2. Primera y segunda formas normales

Los atributos relacionales almacenan valores individuales por fila. Los vectores son valores de un tipo especializado de PostgreSQL y JSONB se utiliza para metadatos complementarios, no como sustituto de relaciones del dominio. Esta interpretación corresponde al modelo relacional extendido de PostgreSQL; cualquier lista de entidades o etiquetas que requiera relaciones propias debe modelarse aparte.

La 2FN exige que cada atributo no primo dependa de la totalidad de cada clave candidata. Las claves compuestas de fragmentos, embeddings visuales y resultados representan identificaciones completas: no basta con el documento, la fotografía o la consulta por sí solos para identificar cada fila. `evidencias_analizadas` solo contiene su clave compuesta y no tiene atributos no clave. Bajo las dependencias documentadas, no se identifican dependencias parciales.

## 3. Dependencias funcionales y tercera forma normal

En la siguiente tabla, “resto” representa los atributos restantes de la relación. Las dependencias desde claves candidatas describen las restricciones de identificación del esquema; el análisis de 3FN considera también dependencias del dominio.

| Relación | Determinantes de clave y dependencias principales |
|---|---|
| funcionarios | id → resto; documento_identidad → resto; correo_institucional → resto |
| expedientes_judiciales | id → resto; codigo_radicado → resto |
| evidencias | id → resto; codigo_rotulo → resto |
| embalajes | id → resto; numero_precinto → resto |
| transferencias_custodia | id → resto; además embalaje_id → evidencia_id |
| peritajes | id → resto; numero_dictamen → resto |
| evidencias_analizadas | (evidencia_id, peritaje_id) es la única clave candidata; no existen atributos no clave |
| fotografias_evidencia | id → resto; codigo_foto → resto |
| documentos_forenses | id → resto |
| embeddings_texto | id → resto; (documento_id, estrategia_chunking, chunk_index) → resto |
| embeddings_imagen | id → resto; (fotografia_id, modelo_vectorizador) → resto |
| preguntas | id → resto |
| consultas | id → resto |
| resultados_recuperacion | id → resto; (consulta_id, posicion) → resto |
| evaluaciones | id → resto; consulta_id → resto |

### 3.1. Separación de preguntas y ejecuciones

En la primera entrega, las consultas almacenaban el texto y los vectores de la pregunta. Con un modelo fijo y una misma pregunta reutilizada en distintas ejecuciones, se presentaba la dependencia de negocio `consulta.id → texto_pregunta → embeddings`. La pregunta podía repetirse para cada estrategia y la respuesta de referencia no tenía representación propia.

El esquema corregido separa `preguntas` de `consultas`: `preguntas.id → texto_pregunta, ground_truth, embedding_texto, embedding_clip, expediente_id`. Por su parte, `consultas.id → pregunta_id, funcionario_id, expediente_id, fecha_hora, estrategia_chunking, respuesta_generada, modelo_llm`. Una pregunta se reutiliza en múltiples ejecuciones sin copiar sus vectores o ground_truth en cada una. El identificador de la pregunta, no el texto aislado, identifica el contexto y la respuesta de referencia. No hay restricción de unicidad sobre el texto de pregunta; el corpus debe evitar duplicados involuntarios.

El expediente en `preguntas` identifica el contexto de referencia y el expediente en `consultas` representa el filtro efectivo de ejecución. Si ambos se definieran obligatoriamente como el mismo dato, aparecería una dependencia adicional `pregunta_id → expediente_id` en consultas, que requeriría eliminar el campo redundante. En el experimento deben mantenerse coherentes cuando corresponda; el esquema actual no obliga a que coincidan.

### 3.2. Custodia y embalaje: excepción explícita

El esquema actual conserva los dos campos `evidencia_id` y `embalaje_id` en transferencias. Como cada embalaje pertenece a una evidencia, se cumple:

- `transferencias_custodia.id → embalaje_id`.
- `embalaje_id → evidencia_id`.
- En consecuencia existe la dependencia transitiva `id → embalaje_id → evidencia_id`.

`embalaje_id` no es superclave de transferencias, pues puede aparecer en varias transferencias; `evidencia_id` tampoco es atributo primo. Por tanto, esta relación **no cumple estrictamente la 3FN**. La versión implementada conserva esta redundancia de manera deliberada para mantener la estructura de las consultas y reglas de custodia acordadas. El trigger y la FK compuesta `(embalaje_id, evidencia_id) → embalajes(id, evidencia_id)` garantizan la correspondencia, pero no eliminan la dependencia transitiva.

Una alternativa estrictamente normalizada sería retirar `evidencia_id` de transferencias y derivar la evidencia mediante el embalaje, adaptando las consultas, índices y trigger de custodia; además habría que preservar la asociación histórica de los embalajes con su evidencia. Esta alternativa requiere aprobación del equipo y una nueva migración; no forma parte del SQL actual.

### 3.3. Otras decisiones de diseño

- El custodio vigente se deriva de la última transferencia o del custodio inicial si no hay transferencias; no se almacena una copia adicional.
- Las relaciones N:M se resuelven mediante `evidencias_analizadas`, con clave primaria compuesta.
- En `documentos_forenses`, la referencia directa al expediente o al peritaje es exclusiva (XOR). Si el documento corresponde a un peritaje, su expediente se obtiene por la relación con peritajes.
- En `resultados_recuperacion`, cada ítem referencia un embedding de texto o de imagen, exactamente uno. `evaluaciones.consulta_id` es único, lo que limita a una evaluación por ejecución.
- Bajo las dependencias identificadas y sin imponer otras dependencias de negocio no documentadas, las demás relaciones son compatibles con 3FN. No se declara conformidad total de todo el esquema debido a la excepción anterior.

## 4. Entorno técnico y protocolo

Entorno confirmado mediante consultas reportadas por el integrante: Neon, base `neondb`, esquema `public`, PostgreSQL 18.7 y pgvector 0.8.6. El script declara compatibilidad objetivo PostgreSQL 16+; ello no significa que se haya probado en todas esas versiones. Neon es el entorno de despliegue; cualquier entorno local debe identificarse por separado. Las pruebas de integridad usan datos ficticios y ROLLBACK; no constituyen resultados del experimento RAG.

El protocolo compartido deberá fijar los identificadores y revisiones de los modelos, el máximo común de tokens comprobado para el modelo textual, top_k, prompt, LLM y métricas. El corpus acordado comprende 20 preguntas, que se ejecutarán con tres estrategias, para 60 ejecuciones previstas. Estos valores son planificación, no resultados observados.
