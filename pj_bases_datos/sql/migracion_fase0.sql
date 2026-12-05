-- Migracion Fase 0: solo para el esquema original de 14 tablas VACIAS.
-- Ejecutar en una rama de prueba Neon primero. No usar si contiene datos.
BEGIN;
DO $$
BEGIN
    IF current_schema() IS DISTINCT FROM 'public' THEN
        RAISE EXCEPTION 'Seleccionar el esquema public antes de migrar';
    END IF;
END;
$$;
LOCK TABLE public.funcionarios, public.expedientes_judiciales, public.evidencias, public.embalajes, public.transferencias_custodia, public.peritajes, public.evidencias_analizadas, public.fotografias_evidencia, public.documentos_forenses, public.embeddings_texto, public.embeddings_imagen, public.consultas, public.resultados_recuperacion, public.evaluaciones IN ACCESS EXCLUSIVE MODE;

DO $$
DECLARE
    tabla text;
    tiene_datos boolean;
BEGIN
    IF to_regclass('public.preguntas') IS NOT NULL THEN
        RAISE EXCEPTION 'La tabla preguntas ya existe; revisar migracion previa';
    END IF;
    FOREACH tabla IN ARRAY ARRAY[
        'funcionarios', 'expedientes_judiciales', 'evidencias', 'embalajes', 'transferencias_custodia', 'peritajes', 'evidencias_analizadas', 'fotografias_evidencia', 'documentos_forenses', 'embeddings_texto', 'embeddings_imagen', 'consultas', 'resultados_recuperacion', 'evaluaciones'
    ] LOOP
        EXECUTE format('SELECT EXISTS (SELECT 1 FROM public.%I)', tabla) INTO tiene_datos;
        IF tiene_datos THEN
            RAISE EXCEPTION 'Migracion cancelada: la tabla % contiene datos', tabla;
        END IF;
    END LOOP;
END;
$$;

-- Preguntas reutilizables; vectores nulos hasta la fase de procesamiento.
CREATE TABLE preguntas (
    id                UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    texto_pregunta    TEXT NOT NULL,
    ground_truth      TEXT NOT NULL,
    embedding_texto   VECTOR(384),
    embedding_clip    VECTOR(512),
    expediente_id     UUID REFERENCES expedientes_judiciales(id),
    CONSTRAINT chk_pregunta_texto_no_vacio CHECK (btrim(texto_pregunta) <> ''),
    CONSTRAINT chk_ground_truth_no_vacio CHECK (btrim(ground_truth) <> '')
);

ALTER TABLE consultas
    ADD COLUMN pregunta_id UUID NOT NULL REFERENCES preguntas(id),
    DROP COLUMN texto_pregunta,
    DROP COLUMN embedding_pregunta,
    DROP COLUMN embedding_pregunta_clip,
    ALTER COLUMN estrategia_chunking SET NOT NULL,
    DROP CONSTRAINT chk_estrategia_consulta,
    ADD CONSTRAINT chk_estrategia_consulta
        CHECK (estrategia_chunking IN ('fixed_size', 'sentence_aware', 'semantic'));

ALTER TABLE embeddings_texto
    DROP CONSTRAINT chk_chunking_texto,
    ADD CONSTRAINT chk_chunking_texto
        CHECK (estrategia_chunking IN ('fixed_size', 'sentence_aware', 'semantic'));

ALTER TABLE embalajes
    ADD CONSTRAINT uq_embalaje_evidencia UNIQUE (id, evidencia_id);

ALTER TABLE transferencias_custodia
    ADD COLUMN embalaje_id UUID NOT NULL REFERENCES embalajes(id),
    ADD CONSTRAINT fk_transferencia_embalaje_evidencia
        FOREIGN KEY (embalaje_id, evidencia_id) REFERENCES embalajes(id, evidencia_id);

CREATE OR REPLACE FUNCTION validar_transferencia_custodia()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_custodio_actual UUID;
    v_fecha_anterior  TIMESTAMPTZ;
    v_hallazgo        TIMESTAMPTZ;
    v_evidencia_embalaje UUID;
BEGIN
    SELECT e.custodio_inicial_id, e.fecha_hora_hallazgo
      INTO v_custodio_actual, v_hallazgo
      FROM evidencias AS e
     WHERE e.id = NEW.evidencia_id
     FOR UPDATE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'No existe la evidencia %', NEW.evidencia_id;
    END IF;

    -- Validar que el embalaje existe y corresponde a la evidencia transferida.
    SELECT e.evidencia_id INTO v_evidencia_embalaje
    FROM embalajes e
    WHERE e.id = NEW.embalaje_id;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'El embalaje indicado no existe o es nulo';
    END IF;
    IF v_evidencia_embalaje IS DISTINCT FROM NEW.evidencia_id THEN
        RAISE EXCEPTION 'El embalaje debe pertenecer a la evidencia transferida';
    END IF;

    SELECT t.funcionario_recibe_id, t.fecha_hora
      INTO v_custodio_actual, v_fecha_anterior
      FROM transferencias_custodia AS t
     WHERE t.evidencia_id = NEW.evidencia_id
     ORDER BY t.fecha_hora DESC, t.id DESC
     LIMIT 1;

    IF NOT FOUND THEN
        SELECT e.custodio_inicial_id
          INTO v_custodio_actual
          FROM evidencias AS e
         WHERE e.id = NEW.evidencia_id;
    END IF;

    IF v_custodio_actual IS DISTINCT FROM NEW.funcionario_entrega_id THEN
        RAISE EXCEPTION 'Transferencia rechazada: el funcionario que entrega no es el custodio vigente';
    END IF;

    IF NEW.fecha_hora < v_hallazgo THEN
        RAISE EXCEPTION 'La transferencia no puede ser anterior al hallazgo registrado';
    END IF;
    IF v_fecha_anterior IS NOT NULL AND NEW.fecha_hora <= v_fecha_anterior THEN
        RAISE EXCEPTION 'La transferencia debe ser posterior a la ultima transferencia';
    END IF;

    RETURN NEW;
END;
$$;

CREATE INDEX idx_transferencias_embalaje ON transferencias_custodia(embalaje_id);
CREATE INDEX idx_consultas_pregunta ON consultas(pregunta_id);
COMMIT;
