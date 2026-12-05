"""Valida ambos corpus antes de cargar Neon. Solo lectura, sin dependencias externas."""
import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
TABLAS = ('funcionarios', 'expedientes_judiciales', 'evidencias', 'embalajes',
          'transferencias_custodia', 'peritajes', 'evidencias_analizadas',
          'documentos_forenses', 'fotografias_evidencia', 'preguntas')
ESPERADO = {'parte1': (28, 7, 15, 15, 38, 7, 13, 20, 30, 10),
            'parte2': (5, 7, 11, 11, 10, 7, 11, 20, 30, 10)}
ROLES = {'investigador', 'custodio', 'perito', 'administrador', 'fiscal'}


class Validador:
    def __init__(self, root):
        self.root = root.resolve()
        self.errores = []
        self.ids = defaultdict(set)
        self.conteos = {}
        self.palabras = {}

    def leer_json(self, ruta):
        return json.loads(ruta.read_text(encoding='utf-8'))

    def leer_texto(self, ruta):
        return ruta.read_text(encoding='utf-8')

    def check(self, condicion, mensaje):
        if not condicion:
            self.errores.append(mensaje)
        return bool(condicion)

    def unico(self, grupo, valor):
        self.check(valor not in self.ids[grupo], f'Duplicado en {grupo}: {valor}')
        self.ids[grupo].add(valor)

    def campos(self, obj, limites, contexto):
        # Limites VARCHAR del schema.sql; None representa TEXT obligatorio.
        for campo, maximo in limites.items():
            v = obj.get(campo)
            if self.check(isinstance(v, str) and bool(v.strip()),
                          f'{contexto}: {campo} ausente o vacio'):
                if maximo is not None:
                    self.check(len(v) <= maximo, f'{contexto}: {campo} supera {maximo} caracteres')

    def fecha(self, valor, contexto):
        f = datetime.fromisoformat(valor)
        if f.tzinfo is None or f.utcoffset() is None:
            raise ValueError(f'{contexto}: fecha sin zona horaria')
        return f

    def archivo(self, parte, carpeta, ruta, contexto):
        p = (self.root / ruta).resolve()
        base = self.root / 'data' / parte / carpeta
        if not self.check(p.is_relative_to(base.resolve()) and p.is_file(),
                          f'{contexto}: archivo inexistente o ruta incorrecta: {ruta}'):
            return None
        return p

    def validar_parte(self, parte):
        base = self.root / 'data' / parte
        datos, fotos, preguntas = [self.leer_json(base / f)
                                   for f in ('expedientes.json', 'imagenes_meta.json', 'preguntas.json')]
        funcs, exps = datos['funcionarios'], datos['expedientes']
        c = Counter()
        c['funcionarios'] = len(funcs)
        c['expedientes_judiciales'] = len(exps)
        c['fotografias_evidencia'] = len(fotos)
        c['preguntas'] = len(preguntas)
        roles = {}
        ev_exp, per_ev, doc_exp = {}, {}, {}
        archivos_doc, archivos_img = set(), set()
        codigos_exp = set()
        for f in funcs:
            k = f['documento_identidad']
            self.campos(f, {'documento_identidad': 20, 'nombre_completo': 120, 'rol': 50,
                            'institucion': 80, 'correo_institucional': 100}, k)
            self.unico('documento_identidad', k)
            self.unico('correo_institucional', f['correo_institucional'])
            self.check(f['rol'] in ROLES, f'{k}: rol invalido')
            roles[k] = f['rol']
        for e in exps:
            k = e['codigo_radicado']; codigos_exp.add(k)
            self.unico('codigo_radicado', k)
            self.campos(e, {'codigo_radicado': 30, 'delito_investigado': 100, 'estado': 30}, k)
            self.fecha(e['fecha_apertura'], k)
            self.check(roles.get(e['fiscal_asignado_doc']) == 'fiscal', f'{k}: fiscal invalido')
            evs = e['evidencias']; pers = e['peritajes']; docs = e['documentos_forenses']
            c['evidencias'] += len(evs); c['peritajes'] += len(pers); c['documentos_forenses'] += len(docs)
            locales = {v['codigo_rotulo'] for v in evs}
            vistos = set()
            # Mismo orden que el cargador: padres primero, luego submuestras.
            for v in sorted(evs, key=lambda x: bool(x.get('evidencia_padre_rotulo'))):
                r = v['codigo_rotulo']; ev_exp[r] = k
                self.unico('codigo_rotulo', r)
                self.campos(v, {'codigo_rotulo': 30, 'tipo_evidencia': 50, 'descripcion_macroscopica': None,
                                'lugar_fijacion': 200, 'estado': 30}, r)
                padre = v.get('evidencia_padre_rotulo')
                self.check(not padre or (padre in vistos and padre != r), f'{r}: padre invalido o fuera de orden')
                vistos.add(r)
                custodio = v['custodio_inicial_doc']
                self.check(v['recolector_doc'] in roles and custodio in roles, f'{r}: funcionario inexistente')
                hallazgo = self.fecha(v['fecha_hora_hallazgo'], r)
                sellos = {}
                c['embalajes'] += len(v['embalajes'])
                for b in v['embalajes']:
                    sello = b['numero_precinto']; self.unico('numero_precinto', sello)
                    self.campos(b, {'tipo_recipiente': 50, 'numero_precinto': 50, 'estado_precinto': 50}, r)
                    sellos[sello] = self.fecha(b['fecha_sellado'], r)
                    self.check(sellos[sello] >= hallazgo, f'{r}: sellado anterior al hallazgo')
                anterior = None
                trs = v['transferencias_custodia']; c['transferencias_custodia'] += len(trs)
                for t in sorted(trs, key=lambda x: self.fecha(x['fecha_hora'], r)):
                    f = self.fecha(t['fecha_hora'], r); sello = t['numero_precinto_ref']
                    self.campos(t, {'motivo_traslado': 150, 'condicion_embalaje': 50}, r)
                    self.check(sello in sellos, f'{r}: precinto ajeno o inexistente: {sello}')
                    self.check(f >= hallazgo and (anterior is None or f > anterior), f'{r}: fecha de transferencia invalida')
                    if sello in sellos:
                        self.check(f >= sellos[sello], f'{r}: transferencia anterior al sellado')
                    recibe = t['funcionario_recibe_doc']
                    self.check(t['funcionario_entrega_doc'] == custodio and recibe in roles and recibe != custodio,
                               f'{r}: cadena de custodia incoherente en {t["fecha_hora"]}')
                    custodio, anterior = recibe, f
            dictamenes = set()
            for p in pers:
                r = p['numero_dictamen']; dictamenes.add(r); self.unico('numero_dictamen', r)
                self.campos(p, {'numero_dictamen': 30, 'disciplina': 50}, r)
                self.check(roles.get(p['perito_doc']) == 'perito', f'{r}: perito invalido')
                if p.get('fecha_emision'):
                    self.fecha(p['fecha_emision'], r)
                links = p['evidencias_analizadas']; per_ev[r] = set(links)
                c['evidencias_analizadas'] += len(links)
                self.check(len(links) == len(set(links)) and set(links) <= locales, f'{r}: evidencias analizadas invalidas')
            for d in docs:
                ruta = d['ruta_archivo']; self.unico('ruta_archivo', ruta)
                self.campos(d, {'titulo': 200, 'tipo_documento': 50, 'idioma': 10, 'ruta_archivo': 255}, ruta)
                self.check(d['idioma'] == 'es', f'{ruta}: idioma distinto de es')
                self.fecha(d['fecha_documento'], ruta)
                ref = d.get('numero_dictamen_ref')
                self.check(not ref or ref in dictamenes, f'{ruta}: dictamen fuera del expediente')
                if 'id_doc_ref' in d:
                    self.unico('id_doc_ref', d['id_doc_ref']); doc_exp[d['id_doc_ref']] = k
                p = self.archivo(parte, 'documentos', ruta, k)
                if p:
                    archivos_doc.add(p)
                    n = len(self.leer_texto(p).split()); self.palabras[ruta] = n
                    self.check(400 <= n <= 800, f'{ruta}: {n} palabras (se requieren 400-800)')
        for f in fotos:
            k = f['codigo_foto']; r = f['evidencia_rotulo']; per = f.get('numero_dictamen_ref')
            ruta = f['url_almacenamiento']; self.unico('codigo_foto', k); self.unico('url_almacenamiento', ruta)
            self.campos(f, {'codigo_foto': 30, 'tipo_encuadre': 50, 'url_almacenamiento': 255}, k)
            self.fecha(f['fecha_captura'], k)
            self.check(r in ev_exp, f'{k}: evidencia inexistente')
            self.check(not per or r in per_ev.get(per, set()), f'{k}: evidencia no analizada por el dictamen')
            if 'codigo_radicado' in f:
                self.check(ev_exp.get(r) == f['codigo_radicado'], f'{k}: expediente incorrecto')
            if 'id_doc_ref' in f:
                self.check(f['id_doc_ref'] in doc_exp and doc_exp[f['id_doc_ref']] == ev_exp.get(r), f'{k}: documento ajeno o inexistente')
            p = self.archivo(parte, 'imagenes', ruta, k)
            if p:
                archivos_img.add(p); contenido = p.read_bytes()
                self.check(contenido.startswith(b'\xff\xd8') and contenido.endswith(b'\xff\xd9'), f'{ruta}: marcadores JPEG invalidos')
        tipos = Counter()
        for q in preguntas:
            k = q['id_pregunta_ref']; self.unico('id_pregunta_ref', k)
            self.unico('texto_pregunta', q['texto_pregunta'])
            self.campos(q, {'texto_pregunta': None, 'ground_truth': None}, f'Pregunta {k}')
            self.check(q['codigo_radicado'] in codigos_exp, f'Pregunta {k}: expediente inexistente')
            tipos[q['tipo_consulta']] += 1
        self.check(tipos == {'hecho_puntual': 5, 'multiparafo': 5}, f'{parte}: distribucion incorrecta {tipos}')
        for carpeta, patron, referenciados in [('documentos', '*.txt', archivos_doc), ('imagenes', '*.jpg', archivos_img)]:
            reales = {p.resolve() for p in (base / carpeta).glob(patron) if p.is_file()}
            self.check(reales == referenciados, f'{parte}/{carpeta}: archivos sin referencia o referencias incompletas: {[p.name for p in sorted(reales ^ referenciados)]}')
        self.conteos[parte] = c
        for tabla, esperado in zip(TABLAS, ESPERADO[parte]):
            self.check(c[tabla] == esperado, f'{parte}: {tabla}={c[tabla]}, esperado={esperado}')
        print(f'\n{parte}: {c["expedientes_judiciales"]} expedientes, {c["documentos_forenses"]} documentos, {c["fotografias_evidencia"]} imagenes, {c["preguntas"]} preguntas')
        print(f'Preguntas: {tipos["hecho_puntual"]} puntuales, {tipos["multiparafo"]} multiparrafo')

    def ejecutar(self):
        for parte in ESPERADO:
            try:
                self.validar_parte(parte)
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
                self.errores.append(f'{parte}: no se pudo completar la validacion: {exc}')
        print('\n--- CONTEOS ---')
        print(f'{"Tabla":26} {"Parte1":>7} {"Parte2":>7} {"Total":>7}')
        for tabla in TABLAS:
            a = self.conteos.get('parte1', {}).get(tabla); b = self.conteos.get('parte2', {}).get(tabla)
            total = a + b if a is not None and b is not None else '-'
            print(f'{tabla:26} {str(a if a is not None else "-"):>7} {str(b if b is not None else "-"):>7} {str(total):>7}')
        if self.palabras:
            print(f'\nDocumentos leidos: {len(self.palabras)}; rango de palabras: {min(self.palabras.values())}-{max(self.palabras.values())}')
        if self.errores:
            print(f'\nERROR: {len(self.errores)} problema(s) detectado(s):')
            for e in self.errores:
                print(' - ' + e)
            print('No ejecutar la carga hasta revisar los errores.')
            return 1
        print('\nOK: validacion integral superada. No se modificaron archivos ni se conecto a Neon.')
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Raiz de pj_bases_datos')
    args = parser.parse_args()
    return Validador(args.root).ejecutar()


if __name__ == '__main__':
    sys.exit(main())
