# Genera, gratis y en local, una ilustración en acuarela de lo que se cuenta cada dos frases de cada vídeo
# (DreamShaper 8 + LCM, sin servicios de pago). Un modelo de lenguaje pequeño y local (Qwen2.5 1.5B) convierte las
# frases en una escena concreta que dibujar; los nombres propios (Darwin…) se dibujan como retrato. Los temas delicados nunca se dibujan literalmente: se cambian por escenas de calma.
# Cerebro y universo: se toma como modelo una foto de referencia (composición, luz, colores, elementos) y se pinta
# encima una acuarela nueva (img2img con mucha fuerza); la foto no aparece nunca en el vídeo.
# Uso: python3 acuarelas.py todo.json carpeta [carpeta_referencias] → carpeta/mapa.json {nombre: [[ruta por frase]]} (mismo formato que fotos.py)
import json, os, re, sys

import cv2
import numpy as np
import torch
from diffusers import LCMScheduler, StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

DELICADO = re.compile(r'suicid|autolesi|matar|muert|morir|arma|pistola|sangr|cortar|violaci|abus|droga|alcohol|borrach|'
                      r'cadáver|guerra|atentad|bomba|disparo|herida|cuchill|veneno|sobredosis|ahorc|desnud|sexo|sexual', re.I)
CALMA = ['two hands holding each other gently', 'a calm sunrise over soft hills', 'a cup of tea by a sunny window',
         'a quiet forest path with soft light', 'a friend comforting another on a bench', 'a calm lake with a small boat']
ESTILO = ('watercolor painting, {}, wet-on-wet watercolor washes, visible brush strokes, pigment bleeding, loose ink linework, '
          'white paper showing through, simple, soft muted colors')
GENTE = ', adults of varied ages wearing everyday casual clothes'
NEG = ('photo, photorealistic, 3d render, anime, manga, digital painting, smooth shading, text, letters, words, watermark, '
       'signature, logo, nsfw, nude, naked, bare skin, cleavage, blood, gore, weapon, violence, ugly, deformed')
SIN_GENTE = 'face, head, person, woman, man, girl, boy, profile, eyes, skull, body, ' + NEG
SISTEMA = ('You turn a sentence from a Spanish wellbeing video into ONE short English image prompt that a viewer would connect '
           'with the sentence. Prefer concrete objects, animals, plants, landscapes or everyday places. Show people only when the '
           'sentence is about people or relationships, and then vary them (age, gender, setting). If the sentence is abstract '
           '(ideas, theories, numbers, definitions, research), use instead a beautiful image of the human brain (glowing neurons, '
           'brain connections) or of the universe (galaxies, stars, nebulae). Max 20 words. No text. Answer only the prompt.')
NO_NOMBRE = set('Seguro Lo En Es Si Todos La El Los Las Un Una Pero Y Cuando Por Para Con Sin Como Ahora Así Hoy Esto Eso Este Esta'.split())
W, H, PASOS, CFG = 352, 624, 5, 1.8

torch.set_num_threads(os.cpu_count() or 4)
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')
llm = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct', dtype=torch.bfloat16)
pipe = StableDiffusionPipeline.from_pretrained('Lykon/dreamshaper-8', torch_dtype=torch.float32, safety_checker=None)
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.load_lora_weights('latent-consistency/lcm-lora-sdv1-5', weight_name='pytorch_lora_weights.safetensors')
pipe.fuse_lora()
pipe.set_progress_bar_config(disable=True)
pinta = StableDiffusionImg2ImgPipeline(**pipe.components)
pinta.set_progress_bar_config(disable=True)
REFS = sys.argv[3] if len(sys.argv) > 3 else ''
CEREBRO = re.compile(r'brain|neuron|synap|cortex|mind map', re.I)
COSMOS = re.compile(r'galax|universe|nebula|cosmos|planet|outer space|starry|stars', re.I)


ABSTRACTO = re.compile(r'\b(study|studies|research|theory|factor|concept|idea|definition|percent|data|evidence|field of|'
                       r'question|process|system|model|hypothes|mechanism|scientist discover)|estudi|investig|teor[ií]a|'
                       r'concepto|definici|porcentaje|%|\bdatos?\b|hip[oó]tesis|mecanismo', re.I)
ABSTRACTAS = ['an anatomical brain with two hemispheres and folds, seen from the side, medical illustration',
              'branching neurons and nerve cells like a glowing tree, medical illustration',
              'top view of a brain, two hemispheres, anatomical sketch',
              'a spiral galaxy with soft nebula clouds', 'a starry universe with colorful nebulae and planets',
              'a network of glowing dots connected by thin lines like a constellation']
CARAS = [cv2.CascadeClassifier(cv2.data.haarcascades + f) for f in ('haarcascade_frontalface_default.xml', 'haarcascade_profileface.xml')]


def tiene_cara(im):
    g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    return any(len(c.detectMultiScale(g, 1.1, 5, minSize=(40, 40))) for c in CARAS)


def concreta(escena, texto, semilla):
    """Si la escena sigue siendo abstracta (ideas, estudios, datos…), se pinta el cerebro o el universo."""
    if ABSTRACTO.search(escena) or ABSTRACTO.search(texto) or len(escena.split()) > 22:
        return ABSTRACTAS[semilla % len(ABSTRACTAS)]
    return escena


def referencia(escena, semilla):
    """Foto de modelo para el cerebro o el universo (o None), recortada a 9:16."""
    tema = 'cerebro' if CEREBRO.search(escena) else 'universo' if COSMOS.search(escena) else None
    if not tema or not REFS or not os.path.isdir(REFS): return None
    fs = sorted(f for f in os.listdir(REFS) if f.startswith(tema + '-'))
    if not fs: return None
    im = Image.open(f'{REFS}/{fs[semilla % len(fs)]}').convert('RGB')
    r = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * r) + 1, int(im.height * r) + 1), Image.LANCZOS)
    return im.crop(((im.width - W) // 2, (im.height - H) // 2, (im.width - W) // 2 + W, (im.height - H) // 2 + H))


def escena_de(texto):
    """Escena concreta para dibujar lo que dice el texto (con el retrato de quien se nombre, si se nombra a alguien)."""
    ids = tok.apply_chat_template([{'role': 'system', 'content': SISTEMA}, {'role': 'user', 'content': texto}],
                                  add_generation_prompt=True, return_tensors='pt', return_dict=True)
    with torch.no_grad():
        out = llm.generate(**ids, max_new_tokens=40, do_sample=False)
    esc = tok.decode(out[0][ids['input_ids'].shape[1]:], skip_special_tokens=True).strip().strip('"').split('\n')[0]
    nombres = []
    for m in re.finditer(r"[A-ZÁÉÍÓÚ][a-záéíóúñ'-]+(?: (?:de |van |von )?[A-ZÁÉÍÓÚ][a-záéíóúñ'-]+)*", texto):
        n, inicio = m.group(0), m.start() == 0 or texto[max(0, m.start() - 2):m.start()].strip() in '.!?¿¡«"'
        if n.split()[0] in NO_NOMBRE or (inicio and ' ' not in n) or len(n) < 4: continue
        nombres.append(n)
    return f'portrait of {nombres[0]}, historical scientist, in his or her study' if nombres else esc


def grupos(frases):
    """Frases de una escena de dos en dos (la última sola si sobra)."""
    return [list(range(i, min(i + 2, len(frases)))) for i in range(0, len(frases), 2)]


if __name__ == '__main__':
    datos = json.load(open(sys.argv[1])); dest = sys.argv[2]; os.makedirs(dest, exist_ok=True)
    mapa_f = f'{dest}/mapa.json'
    mapa = json.load(open(mapa_f)) if os.path.exists(mapa_f) else {}
    for n, x in enumerate(datos):
        if x['nombre'] in mapa: continue
        rutas = []
        for i, e in enumerate(x['escenas']):
            gs = grupos(e['frases'])
            textos = [' '.join(e['frases'][k]['texto'] for k in g) for g in gs]
            fila = [None] * len(e['frases'])
            for j, (g, es) in enumerate(zip(gs, textos)):
                ruta = f'{dest}/{x["nombre"]}-{i}-{j}.jpg'
                if not os.path.exists(ruta):
                    escena = CALMA[(i + j) % len(CALMA)] if DELICADO.search(es + ' ' + e['titulo']) else escena_de(es)[:300]
                    semilla = n * 1000 + i * 50 + j
                    if not escena.startswith('portrait of'): escena = concreta(escena, es, semilla)
                    ref = referencia(escena, semilla)
                    vacia = bool(CEREBRO.search(escena) or COSMOS.search(escena))  # cerebro y universo: sin personas ni caras
                    for intento in range(4):
                        sem = torch.manual_seed(semilla + 1000 * intento)
                        if ref is not None and COSMOS.search(escena):  # universo: se repinta en acuarela siguiendo la imagen de modelo
                            im = pinta(ESTILO.format(escena), negative_prompt=SIN_GENTE, image=ref, strength=0.75, num_inference_steps=6,
                                       guidance_scale=CFG, generator=sem).images[0]
                        else:
                            im = pipe(ESTILO.format(escena) + ('' if vacia else GENTE), negative_prompt=SIN_GENTE if vacia else NEG,
                                      num_inference_steps=PASOS, guidance_scale=CFG, width=W, height=H, generator=sem).images[0]
                        if not (vacia and tiene_cara(im)): break
                    im.save(ruta, quality=90)
                    print('  ', ruta.rsplit('/', 1)[1], '|', escena, flush=True)
                for k in g: fila[k] = ruta
            rutas.append(fila)
        mapa[x['nombre']] = rutas
        json.dump(mapa, open(mapa_f + '.tmp', 'w')); os.replace(mapa_f + '.tmp', mapa_f)
        print(n + 1, len(datos), x['nombre'], flush=True)
