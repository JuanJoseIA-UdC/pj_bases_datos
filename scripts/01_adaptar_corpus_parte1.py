"""Adaptar los JSON de parte1 al contrato de 00_seed_relacional.py.
Por defecto solo valida; --apply guarda los tres JSON. No conecta a Neon.
"""
import argparse
import json
from pathlib import Path
from datetime import datetime
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent


def exigir(condicion, mensaje):
    if not condicion:
        raise ValueError(mensaje)


def renombrar(obj, campos):
    salida = dict(obj)
    for anterior, nuevo in campos.items():
        salida[nuevo] = salida.pop(anterior)
    return salida


def adaptar(expedientes, fotos, preguntas):
    funcionarios, nuevos = [], []
    for exp in expedientes:
        funcionarios.extend(renombrar(f, {
            'documento_id': 'documento_identidad', 'nombre': 'nombre_completo'
        }) for f in exp['funcionarios'])
        e = renombrar(exp, {'codigo_expediente': 'codigo_radicado',
                           'fiscal_asignado_id': 'fiscal_asignado_doc'})
        e.pop('funcionarios')
        e['evidencias'] = []
        for ev in exp['evidencias']:
            v = renombrar(ev, {'codigo_evidencia': 'codigo_rotulo',
                'tipo': 'tipo_evidencia', 'descripcion': 'descripcion_macroscopica',
                'recolector_id': 'recolector_doc', 'custodio_inicial_id': 'custodio_inicial_doc',
                'evidencia_padre_id': 'evidencia_padre_rotulo'})
            emb = renombrar(v.pop('embalaje'), {'numero_sello': 'numero_precinto',
                'tipo_contenedor': 'tipo_recipiente'})
            v['embalajes'] = [emb]
            v['transferencias_custodia'] = []
            for tr in ev['transferencias_custodia']:
                exigir(tr['embalaje_id'] == emb['codigo_embalaje'], 'Embalaje incorrecto: ' + v['codigo_rotulo'])
                t = renombrar(tr, {'entrega_funcionario_id': 'funcionario_entrega_doc',
                    'recibe_funcionario_id': 'funcionario_recibe_doc', 'motivo': 'motivo_traslado'})
                t['numero_precinto_ref'] = emb['numero_precinto']
                v['transferencias_custodia'].append(t)
            e['evidencias'].append(v)
        e['peritajes'] = [renombrar(p, {'perito_id': 'perito_doc'}) for p in exp['peritajes']]
        e['documentos_forenses'] = []
        for doc in e.pop('documentos'):
            d = renombrar(doc, {'fecha': 'fecha_documento', 'archivo_texto': 'ruta_archivo',
                               'numero_dictamen': 'numero_dictamen_ref'})
            d['ruta_archivo'] = 'data/parte1/' + d['ruta_archivo']
            e['documentos_forenses'].append(d)
        nuevos.append(e)
    imagenes = []
    for foto in fotos:
        f = renombrar(foto, {'codigo_expediente': 'codigo_radicado', 'codigo_evidencia': 'evidencia_rotulo',
            'ruta_archivo': 'url_almacenamiento', 'descripcion': 'descripcion_tecnica',
            'numero_dictamen': 'numero_dictamen_ref'})
        f['codigo_foto'] = 'FOTO-' + f"{int(f['id_img_ref'].split('_')[-1]):03d}"
        f['url_almacenamiento'] = 'data/parte1/' + f['url_almacenamiento']
        imagenes.append(f)
    preguntas_nuevas = [renombrar(p, {'id_pregunta': 'id_pregunta_ref',
                                      'codigo_expediente': 'codigo_radicado'}) for p in preguntas]
    return {'funcionarios': funcionarios, 'expedientes': nuevos}, imagenes, preguntas_nuevas


def unicos(registros, campo):
    valores = [x[campo] for x in registros]
    exigir(len(valores) == len(set(valores)), f'Duplicados en {campo}')
    return set(valores)


def validar(root, datos, fotos, preguntas):
    funcionarios = datos['funcionarios']; expedientes = datos['expedientes']
    ids_f = unicos(funcionarios, 'documento_identidad')
    unicos(funcionarios, 'correo_institucional')
    ids_e = unicos(expedientes, 'codigo_radicado')
    evs = [v for e in expedientes for v in e['evidencias']]
    unicos(evs, 'codigo_rotulo')
    peritajes = [p for e in expedientes for p in e['peritajes']]
    unicos(peritajes, 'numero_dictamen')
    documentos = [d for e in expedientes for d in e['documentos_forenses']]
    unicos(documentos, 'ruta_archivo'); unicos(documentos, 'id_doc_ref')
    embalajes = [b for v in evs for b in v['embalajes']]
    unicos(embalajes, 'numero_precinto')
    unicos(fotos, 'codigo_foto'); unicos(fotos, 'url_almacenamiento')
    unicos(preguntas, 'id_pregunta_ref')
    unicos(preguntas, 'texto_pregunta')
    asociaciones = {}; docs_por_exp = {}; ev_por_exp = {}; total_tr = 0
    for e in expedientes:
        codigo = e['codigo_radicado']
        exigir(e['fiscal_asignado_doc'] in ids_f, codigo + ': fiscal inexistente')
        locales = {v['codigo_rotulo'] for v in e['evidencias']}
        ev_por_exp[codigo] = locales
        vistos = set()
        for v in sorted(e['evidencias'], key=lambda x: bool(x['evidencia_padre_rotulo'])):
            rotulo = v['codigo_rotulo']; padre = v['evidencia_padre_rotulo']
            exigir(not padre or padre in vistos, rotulo + ': padre inexistente o fuera de orden')
            vistos.add(rotulo)
            exigir(v['recolector_doc'] in ids_f and v['custodio_inicial_doc'] in ids_f, rotulo + ': funcionario inexistente')
            sellos = {b['numero_precinto']: b for b in v['embalajes']}
            custodio = v['custodio_inicial_doc']; anterior = datetime.fromisoformat(v['fecha_hora_hallazgo'])
            for t in sorted(v['transferencias_custodia'], key=lambda x: datetime.fromisoformat(x['fecha_hora'])):
                fecha = datetime.fromisoformat(t['fecha_hora'])
                exigir(t['numero_precinto_ref'] in sellos, rotulo + ': precinto inexistente')
                exigir(fecha > anterior and fecha >= datetime.fromisoformat(sellos[t['numero_precinto_ref']]['fecha_sellado']), rotulo + ': fecha incoherente')
                exigir(t['funcionario_entrega_doc'] == custodio and t['funcionario_recibe_doc'] in ids_f and t['funcionario_recibe_doc'] != custodio, rotulo + ': custodia incoherente')
                custodio = t['funcionario_recibe_doc']; anterior = fecha; total_tr += 1
        dictamenes = set()
        for p in e['peritajes']:
            exigir(p['perito_doc'] in ids_f and set(p['evidencias_analizadas']) <= locales, codigo + ': peritaje incoherente')
            dictamenes.add(p['numero_dictamen']); asociaciones[p['numero_dictamen']] = set(p['evidencias_analizadas'])
        docs_por_exp[codigo] = {d['id_doc_ref'] for d in e['documentos_forenses']}
        for d in e['documentos_forenses']:
            exigir(not d['numero_dictamen_ref'] or d['numero_dictamen_ref'] in dictamenes, codigo + ': dictamen documental inexistente')
            ruta = root / d['ruta_archivo']
            exigir(ruta.is_file(), f'Falta {ruta}')
            n = len(ruta.read_text(encoding='utf-8').split())
            exigir(400 <= n <= 800, f'{ruta}: {n} palabras')
    for f in fotos:
        codigo = f['codigo_radicado']; ev = f['evidencia_rotulo']; per = f['numero_dictamen_ref']
        exigir(ev in ev_por_exp.get(codigo, set()), f['codigo_foto'] + ': evidencia inexistente')
        exigir(f['id_doc_ref'] in docs_por_exp.get(codigo, set()), f['codigo_foto'] + ': documento inexistente')
        exigir(not per or ev in asociaciones.get(per, set()), f['codigo_foto'] + ': asociación evidencia/peritaje incorrecta')
        ruta = root / f['url_almacenamiento']
        exigir(ruta.is_file(), f'Falta {ruta}')
        with ruta.open('rb') as archivo:
            exigir(archivo.read(2) == b'\xff\xd8', f'{ruta}: cabecera no JPEG')
    for p in preguntas:
        exigir(p['codigo_radicado'] in ids_e and p['texto_pregunta'].strip() and p['ground_truth'].strip(), 'Pregunta inválida')
    tipos = Counter(p['tipo_consulta'] for p in preguntas)
    exigir(tipos == {'hecho_puntual': 5, 'multiparafo': 5}, f'Tipos de pregunta inesperados: {tipos}')
    conteos = {'Funcionarios': len(funcionarios), 'Expedientes': len(expedientes), 'Evidencias': len(evs),
               'Embalajes': len(embalajes), 'Transferencias': total_tr, 'Peritajes': len(peritajes),
               'Documentos': len(documentos), 'Fotografias': len(fotos), 'Preguntas': len(preguntas)}
    exigir(list(conteos.values()) == [28,7,15,15,38,7,20,30,10], f'Conteos inesperados: {conteos}')
    for k, v in conteos.items(): print(f'{k}: {v}')
    print('Preguntas: 5 puntuales y 5 multiparafo')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Guardar los JSON adaptados tras validar')
    parser.add_argument('--root', type=Path, default=ROOT, help='Raiz de pj_bases_datos')
    args = parser.parse_args()
    carpeta = args.root / 'data' / 'parte1'
    rutas = [carpeta / f for f in ('expedientes.json', 'imagenes_meta.json', 'preguntas.json')]
    originales = [json.loads(r.read_text(encoding='utf-8')) for r in rutas]
    if isinstance(originales[0], dict):
        exigir(isinstance(originales[0].get('expedientes'), list), 'Formato desconocido')
        nuevos = originales
        print('Los JSON ya tienen estructura adaptada.')
    else:
        nuevos = adaptar(*originales)
    validar(args.root, *nuevos)
    if args.apply:
        # Serializar todos antes de modificar cualquiera.
        contenidos = [json.dumps(x, ensure_ascii=False, indent=4) + '\n' for x in nuevos]
        for ruta, contenido in zip(rutas, contenidos):
            temporal = ruta.with_suffix('.json.tmp')
            temporal.write_text(contenido, encoding='utf-8')
            temporal.replace(ruta)
        print('OK: JSON adaptados y guardados. No se conecto a Neon.')
    else:
        print('OK: simulacion completada. No se modificaron los archivos.')

if __name__ == '__main__':
    main()
