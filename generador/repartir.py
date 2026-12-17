# Elige los vídeos de esta parte: python3 repartir.py todo.json parte total salida.json
import json, sys
d = json.load(open(sys.argv[1])); p, n = int(sys.argv[2]), int(sys.argv[3])
json.dump([x for i, x in enumerate(d) if i % n == p], open(sys.argv[4], 'w'))
