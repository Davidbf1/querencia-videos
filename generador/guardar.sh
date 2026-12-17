#!/bin/bash
# Mientras se pintan las acuarelas, monta cada vídeo en cuanto tiene sus imágenes y lo sube a la web (así no se pierde nada si el trabajo se corta).
# Uso: guardar.sh parte.json acu videos pid_del_generador
subir() {
  python3 generador/render-fotos.py "$1" "$2" "$3" || true
  nuevos=$(cd "$3" && ls *.mp4 2>/dev/null | while read f; do [ -e "$f.subido" ] || echo "$f"; done)
  [ -z "$nuevos" ] && return
  for f in $nuevos; do cp "$3/$f" "pub/$f"; done
  (cd pub && git add --sparse -- $nuevos && git commit -qm "Vídeos con ilustraciones en acuarela" && \
    for i in 1 2 3 4 5 6; do git pull -q --rebase origin main && git push -q origin HEAD:main && break; sleep $((RANDOM % 20 + 5)); done) && \
    for f in $nuevos; do touch "$3/$f.subido"; done
}
while kill -0 "$4" 2>/dev/null; do sleep 120; subir "$1" "$2" "$3"; done
subir "$1" "$2" "$3"
