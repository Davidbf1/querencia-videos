# Vídeos que faltan por pintar con el estilo actual: los que no se han vuelto a subir desde que cambió el estilo
# (fecha en generador/version-estilo.txt). Uso: python3 pendientes.py todo.json salida.json
import json, subprocess, sys
from datetime import datetime
desde = datetime.fromisoformat(open('generador/version-estilo.txt').read().strip()).timestamp()
hechos = set()
fecha = None
for l in subprocess.run(['git', 'log', '--format=@%ct', '--name-only', '--', '*.mp4'], capture_output=True, text=True).stdout.splitlines():
    if l.startswith('@'): fecha = int(l[1:])
    elif l.strip() and fecha and fecha > desde: hechos.add(l.strip()[:-4])
todo = json.load(open(sys.argv[1]))
falta = [x for x in todo if x['nombre'] not in hechos]
json.dump(falta, open(sys.argv[2], 'w'))
print(len(todo) - len(falta), 'hechos,', len(falta), 'pendientes')
