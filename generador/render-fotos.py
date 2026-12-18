# Vídeos a pantalla completa contados con fotos: cada frase que dice la voz se acompaña de una foto de lo que nombra
# (elegida por fotos.py), con un movimiento lento de cámara, fundido entre fotos y el subtítulo abajo. Sin títulos.
# Uso: python3 render-fotos.py todo.json carpeta_fotos carpeta_salida [filtro] [parte/total]
import json, os, subprocess, sys, tempfile, wave

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from piper import PiperVoice, SynthesisConfig

W, H, FPS = 480, 854, 20
PIPER = os.environ.get('PIPER_VOZ', '/home/user/Pruebas/herramientas/voces/piper/es_ES-sharvard-medium.onnx')
f_fra = ImageFont.truetype(os.environ.get('FUENTE', '/usr/share/fonts/opentype/inter/Inter-Bold.otf'), 27)
PAUSA, FIN_ESCENA, FUNDIDO, ZOOM = 0.3, 0.5, 0.5, 1.10
voz_m = PiperVoice.load(PIPER)
cfg = SynthesisConfig(speaker_id=1, length_scale=1.12)


def lineas(texto, fuente, ancho):
    out, cur = [], ''
    for p in texto.split():
        t = (cur + ' ' + p).strip()
        if fuente.getlength(t) <= ancho: cur = t
        else: out.append(cur); cur = p
    if cur: out.append(cur)
    return out


def lienzo(ruta):
    """Foto ajustada a 9:16 (algo mayor, para poder moverla). Si es apaisada, se rellena con la misma foto desenfocada."""
    im = Image.open(ruta).convert('RGB')
    gw, gh = int(W * ZOOM), int(H * ZOOM)
    r = max(gw / im.width, gh / im.height)
    fondo = im.resize((int(im.width * r) + 1, int(im.height * r) + 1), Image.BILINEAR)
    fondo = fondo.crop(((fondo.width - gw) // 2, (fondo.height - gh) // 2, (fondo.width - gw) // 2 + gw, (fondo.height - gh) // 2 + gh))
    if im.width / im.height > 0.8:  # apaisada: se ve entera en el centro sobre su propio fondo desenfocado
        fondo = fondo.filter(ImageFilter.GaussianBlur(18)).point(lambda v: int(v * 0.55))
        r = gw / im.width
        fr = im.resize((gw, int(im.height * r)), Image.LANCZOS)
        fondo.paste(fr, (0, int(gh * 0.42 - fr.height / 2)))
    return fondo


def subtitulos(texto):
    """Subtítulo en páginas de 4 líneas como máximo; cada página dura según sus letras. → [(capa, fracción donde acaba)]"""
    ls = lineas(texto, f_fra, W - 56)
    pags = [ls[i:i + 4] for i in range(0, len(ls), 4)] or [[]]
    tot = sum(len(' '.join(p)) for p in pags) or 1
    out, acu = [], 0
    for p in pags:
        acu += len(' '.join(p)); out.append((subtitulo(p), acu / tot))
    return out


def subtitulo(ls):
    capa = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    alto = len(ls) * 36
    y0 = H - 70 - alto
    sombra = Image.new('L', (W, H), 0)
    ImageDraw.Draw(sombra).rectangle((0, y0 - 70, W, H), fill=150)
    sombra = sombra.filter(ImageFilter.GaussianBlur(40))
    capa.putalpha(sombra)
    d = ImageDraw.Draw(capa)
    y = y0
    for l in ls:
        x = (W - f_fra.getlength(l)) / 2
        d.text((x + 1, y + 2), l, font=f_fra, fill=(0, 0, 0, 200))
        d.text((x, y), l, font=f_fra, fill=(255, 255, 255, 255)); y += 36
    return capa


def encuadre(lz, t, k):
    """Movimiento lento (alterna acercar/alejar y dirección según k). t en [0,1]."""
    gw, gh = lz.size
    z = 1 + (ZOOM - 1) * (t if k % 2 == 0 else 1 - t)
    cw, ch = gw / z, gh / z
    dx = (gw - cw) * (t if k % 3 else 1 - t)
    dy = (gh - ch) * 0.5
    return lz.transform((W, H), Image.EXTENT, (dx, dy, dx + cw, dy + ch), Image.BILINEAR)


def video(x, mapa, dest):
    with tempfile.TemporaryDirectory() as tmp:
        partes, sr = [], None
        for i, e in enumerate(x['escenas']):
            for j, fr in enumerate(e['frases']):
                fw = f'{tmp}/{i}_{j}.wav'
                with wave.open(fw, 'wb') as w: voz_m.synthesize_wav(fr['voz'], w, syn_config=cfg)
                with wave.open(fw) as w: sr = w.getframerate(); pcm = w.readframes(w.getnframes())
                dur = len(pcm) / 2 / sr + PAUSA + (FIN_ESCENA if j == len(e['frases']) - 1 else 0)
                partes.append(dict(foto=mapa[i][j], fr=fr['texto'], pcm=pcm, dur=dur))
        fa = f'{tmp}/voz.wav'
        with wave.open(fa, 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            for p in partes:
                w.writeframes(p['pcm'] + b'\0\0' * (int(p['dur'] * sr) - len(p['pcm']) // 2))
        total = sum(int(round(p['dur'] * FPS)) for p in partes)
        ff = subprocess.Popen(['ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                               '-i', fa, '-map', '0:v', '-map', '1:a', '-shortest',
                               '-vf', f'fade=t=in:st=0:d=0.4,fade=t=out:st={total / FPS - 0.5:.2f}:d=0.5,format=yuv420p',
                               '-c:v', 'libx264', '-preset', 'slow', '-crf', '33', '-g', str(2 * FPS), '-sc_threshold', '0', '-c:a', 'aac', '-b:a', '40k',
                               '-ar', '22050', '-ac', '1', '-movflags', '+faststart', dest],
                              stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Frases seguidas con la misma imagen comparten un único movimiento de cámara (sin saltos entre frases).
        g, off = -1, 0
        for q, p in enumerate(partes):
            if q == 0 or partes[q - 1]['foto'] != p['foto']: g += 1; off = 0
            p['g'], p['off'], off = g, off, off + int(round(p['dur'] * FPS))
        largo = {}
        for p in partes: largo[p['g']] = largo.get(p['g'], 0) + int(round(p['dur'] * FPS))
        hecho, prev, lz_cache = 0, None, {}
        for p in partes:
            k, lg = p['g'], largo[p['g']]
            if p['foto'] not in lz_cache: lz_cache = {p['foto']: lienzo(p['foto'])}
            lz, subs = lz_cache[p['foto']], subtitulos(p['fr'])
            n = int(round(p['dur'] * FPS)); nf = int(FUNDIDO * FPS)
            misma = prev is not None and prev[0] == p['foto']
            for f in range(n):
                im = encuadre(lz, (p['off'] + f) / max(1, lg - 1), k).convert('RGBA')
                if prev is not None and f < nf and not misma:
                    im = Image.blend(encuadre(prev[1], 1.0, k - 1).convert('RGBA'), im, (f + 1) / (nf + 1))
                im.alpha_composite(next(c for c, fin in subs if (f + 1) / n <= fin + 1e-9))
                ImageDraw.Draw(im).rectangle((0, 0, int(W * (hecho + f) / total), 3), fill=(255, 255, 255, 170))
                ff.stdin.write(im.convert('RGB').tobytes())
            hecho += n; prev = (p['foto'], lz)
        ff.stdin.close(); ff.wait()
        if ff.returncode: raise RuntimeError('ffmpeg')


if __name__ == '__main__':
    datos = json.load(open(sys.argv[1])); fotos = sys.argv[2]; sal = sys.argv[3]
    filtro = sys.argv[4] if len(sys.argv) > 4 else ''
    parte, partes = map(int, (sys.argv[5] if len(sys.argv) > 5 else '0/1').split('/'))
    mapa = json.load(open(f'{fotos}/mapa.json'))
    os.makedirs(sal, exist_ok=True)
    for n, x in enumerate(datos):
        if n % partes != parte or (filtro and filtro not in x['nombre']) or x['nombre'] not in mapa: continue
        dest = f"{sal}/{x['nombre']}.mp4"
        if os.path.exists(dest) or os.path.exists(dest + '.hecho'): continue  # .hecho: ya montado y subido
        tmp = f'{dest}.{os.getpid()}.mp4'; video(x, mapa[x['nombre']], tmp); os.replace(tmp, dest)
        print(x['nombre'], os.path.getsize(dest) // 1024, 'KB', flush=True)
