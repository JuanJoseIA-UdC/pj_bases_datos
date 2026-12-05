-- F05: normalizar el esquema de 15 tablas anterior a esta correccion.
-- Preparar primero una copia desechable. No usar contra el esquema de 14 tablas.
-- Conserva UUID, embalajes, transferencias y evidencia derivada. No ejecuta cargas.
BEGIN;
DO $$
BEGIN
    IF current_schema() IS DISTINCT FROM 'public' THEN
        RAISE EXCEPTION 'Seleccionar el esquema public antes de migrar';
    END IF;
    IF to_regclass('public.preguntas') IS NULL THEN
        RAISE EXCEPTION 'Se requiere el esquema de 15 tablas';
    END IF;
END;
$$;

LOCK TABLE public.evidencias, public.embalajes, public.transferencias_custodia
    IN ACCESS EXCLUSIVE MODE;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'transferencias_custodia'
          AND column_name = 'evidencia_id'
    ) THEN
        RAISE EXCEPTION 'F05 ya aplicada o esquema de origen incompatible';
    END IF;
    IF EXISTS (
        SELECT 1 FROM transferencias_custodia t
        LEFT JOIN embalajes b ON b.id = t.embalaje_id
        WHERE b.id IS NULL OR t.evidencia_id IS DISTINCT FROM b.evidencia_id
    ) THEN
        RAISE EXCEPTION 'Custodia incoherente; no se eliminara la referencia redundante';
    END IF;
END;
$$;

-- Fotografia logica de TODOS los atributos y de la evidencia de cada evento.
CREATE TEMP TABLE f05_custodia_antes ON COMMIT DROP AS
SELECT t.id, t.evidencia_id, t.embalaje_id, t.funcionario_entrega_id,
       t.funcionario_recibe_id, t.fecha_hora, t.motivo_traslado,
       t.condicion_embalaje, t.observaciones
FROM transferencias_custodia t;

ALTER TABLE transferencias_custodia
    DROP CONSTRAINT fk_transferencia_embalaje_evidencia;
DROP INDEX idx_transferencias_evidencia_fecha;
DROP INDEX idx_transferencias_embalaje;
ALTER TABLE transferencias_custodia DROP COLUMN evidencia_id;
ALTER TABLE embalajes DROP CONSTRAINT uq_embalaje_evidencia;

-- F05: derivar la evidencia requiere conservar inmutable su origen.
CREATE OR REPLACE FUNCTION proteger_evidencia_embalaje()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    IF OLD.id IS DISTINCT FROM NEW.id
       OR OLD.evidencia_id IS DISTINCT FROM NEW.evidencia_id THEN
        RAISE EXCEPTION 'No se permite cambiar la identidad ni la evidencia de un embalaje';
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER trg_proteger_evidencia_embalaje
BEFORE UPDATE ON embalajes
FOR EACH ROW EXECUTE FUNCTION proteger_evidencia_embalaje();

CREATE OR REPLACE FUNCTION validar_transferencia_custodia()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_custodio_actual UUID;
    v_fecha_anterior TIMESTAMPTZ;
    v_hallazgo TIMESTAMPTZ;
    v_evidencia_id UUID;
BEGIN
    -- La transferencia identifica su evidencia exclusivamente por el embalaje.
    SELECT b.evidencia_id INTO v_evidencia_id
      FROM embalajes b
     WHERE b.id = NEW.embalaje_id
     FOR SHARE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'El embalaje indicado no existe o es nulo';
    END IF;

    SELECT e.custodio_inicial_id, e.fecha_hora_hallazgo
      INTO v_custodio_actual, v_hallazgo
      FROM evidencias e
     WHERE e.id = v_evidencia_id
     FOR UPDATE;
    IF NOT FOUND THEN
        RAISE EXCEPTION 'No existe la evidencia %', v_evidencia_id;
    END IF;

    SELECT t.funcionario_recibe_id, t.fecha_hora
      INTO v_custodio_actual, v_fecha_anterior
      FROM transferencias_custodia t
      JOIN embalajes b ON b.id = t.embalaje_id
     WHERE b.evidencia_id = v_evidencia_id
     ORDER BY t.fecha_hora DESC, t.id DESC
     LIMIT 1;
    IF NOT FOUND THEN
        SELECT e.custodio_inicial_id INTO v_custodio_actual
          FROM evidencias e WHERE e.id = v_evidencia_id;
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

CREATE INDEX idx_embalajes_evidencia ON embalajes(evidencia_id);
CREATE INDEX idx_transferencias_embalaje_fecha
    ON transferencias_custodia(embalaje_id, fecha_hora DESC);

-- La eliminacion de la columna no puede alterar ningun evento ni su origen.
DO $$
BEGIN
    IF EXISTS (
        (SELECT * FROM f05_custodia_antes
         EXCEPT
         SELECT t.id, b.evidencia_id, t.embalaje_id, t.funcionario_entrega_id,
                t.funcionario_recibe_id, t.fecha_hora, t.motivo_traslado,
                t.condicion_embalaje, t.observaciones
         FROM transferencias_custodia t JOIN embalajes b ON b.id = t.embalaje_id)
        UNION ALL
        (SELECT t.id, b.evidencia_id, t.embalaje_id, t.funcionario_entrega_id,
                t.funcionario_recibe_id, t.fecha_hora, t.motivo_traslado,
                t.condicion_embalaje, t.observaciones
         FROM transferencias_custodia t JOIN embalajes b ON b.id = t.embalaje_id
         EXCEPT SELECT * FROM f05_custodia_antes)
    ) THEN
        RAISE EXCEPTION 'La migracion no preservo los eventos de custodia';
    END IF;
END;
$$;
COMMIT;
