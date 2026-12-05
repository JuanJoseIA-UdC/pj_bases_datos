"""Normaliza fechas administrativas de parte2, preservando su precision original.
Sin --apply solo simula. No cambia fechas de custodia ni conecta a Neon.
"""
import argparse
import json
import re
from collections import Counter
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def normalizar(datos):
    cambios = Counter()
    def ajustar(obj, campo):
        valor = obj[campo]
        if not isinstance(valor, str):
            raise ValueError(f'{campo}: se esperaba una fecha en texto')
        if re.fullmatch(r'\d{4}-\d{2}-\d{2}', valor):
            date.fromisoformat(valor)
            original = campo + '_original'
            precision = campo + '_precision'
            if original in obj and obj[original] != valor:
                raise ValueError(f'{campo}: fecha original contradictoria')
            if precision in obj and obj[precision] != 'dia':
                raise ValueError(f'{campo}: precision original contradictoria')
            obj[original] = valor
            obj[precision] = 'dia'
            obj[campo] = valor + 'T00:00:00-05:00'
            cambios[campo] += 1
        else:
            fecha = datetime.fromisoformat(valor)
            if fecha.utcoffset() is None:
                raise ValueError(f'{campo}: hora sin zona; requiere revision manual: {valor}')
    for exp in datos['expedientes']:
        ajustar(exp, 'fecha_apertura')
        for per in exp['peritajes']:
            if per.get('fecha_emision') is not None:
                ajustar(per, 'fecha_emision')
        for doc in exp['documentos_forenses']:
            ajustar(doc, 'fecha_documento')
    return cambios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    ruta = args.root / 'data' / 'parte2' / 'expedientes.json'
    datos = json.loads(ruta.read_text(encoding='utf-8'))
    cambios = normalizar(datos)
    for campo in ('fecha_apertura', 'fecha_emision', 'fecha_documento'):
        print(f'{campo}: {cambios[campo]}')
    print('Total fechas por normalizar:', sum(cambios.values()))
    if args.apply and cambios:
        temporal = ruta.with_suffix('.json.tmp')
        temporal.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporal.replace(ruta)
        print('OK: expedientes.json actualizado. No se modificaron otros archivos.')
    elif args.apply:
        print('OK: no hay cambios pendientes.')
    else:
        print('OK: simulacion. No se modificaron archivos.')


if __name__ == '__main__':
    main()
