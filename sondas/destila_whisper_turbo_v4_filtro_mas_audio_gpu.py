"""destila-whisper-turbo-v4-filtro (19 dic 2026, Claude Duet): igual a v3 (todo el audio fuera del examen), un solo cambio: filtro de pseudoetiquetas de Distil-Whisper (se descarta el trozo si el maestro voraz y el maestro haz 5 difieren en WER > 10 %). Kaggle GPU. PÚBLICO: no trae ningún texto privado.
Maestro whisper-large-v3 (haz 5) pseudoetiqueta los audios del 27 nov (entrenamiento); alumno whisper-large-v3-turbo + LoRA (3 semillas);
se mide en los 10 audios del 8 dic (examen). Transcripciones solo CIFRADAS en sobre.json (RSA-OAEP + AES-256-GCM)."""
import subprocess, sys, os, glob, json, time, hashlib, base64, platform, random
def log(*a): print('@@', *a, flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'peft==0.17.1', 'cryptography'], capture_output=True, text=True)
log('PIP', r.returncode)
assert r.returncode == 0
import gc
import numpy as np, torch, librosa
assert torch.cuda.is_available(), 'sin GPU'
PUB = """-----BEGIN PUBLIC KEY-----
MIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEApsKirGUc/I37wuDGR6Ha
i0/gLFCOkYlY5eFp8N+0JU9SuFlaTNVF4Iz/juifvc9uGH4bzUNF0pKQjqDG3fD0
fW7dBmPURch7Y1UcARuJQ5koFkTOUZnURYaeTLQS6pkO8RVpalD8usuuA6SGWA85
yMxT6VeqN+wUxCXVqbu+0F3/N8PDxg+mpEx058RRCoBMAjMgkTImvTfzpUYSR2CA
K0VoGUxvRfgFxHM7qompGVQEkjXGNQMETgyM2UG8Ogh8QzOxoMFOClnXI/Y5Z8ux
RlfRkg6PtEeWkknuK6Zt6R04L4SSse7ro1aHfQDDoJr2isenPwU1tJ3TCu/DeHgo
Wn3lStt9zpMAStlk/14ipoWba5UTD98aFmNmQTp6OrHsQ/2AgtvUL8Ug03bPZR3D
Y0AlI+anMfONkIfgIpfE/kGs/gJvzRBVtMPaBK2gvJNnNTgTTqkFuOXf/8exkTPD
oxhfKZ5A1O7s2w8Xy/For46oi2s+6lUq46puEOHkEXZVAgMBAAE=
-----END PUBLIC KEY-----"""
todos = sorted(glob.glob('/kaggle/input/**/AUDIO-2026-1*.m4a', recursive=True))
EXT = ('.m4a', '.wav', '.mp3', '.ogg', '.opus', '.aac', '.flac')
todos = sorted(p for p in glob.glob('/kaggle/input/**/*', recursive=True) if p.lower().endswith(EXT))
_exa_sha = {hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in todos if os.path.basename(p).startswith('AUDIO-2026-12-08-')}
_vistos, ent = set(_exa_sha), []
for p in todos:
    if os.path.basename(p).startswith('AUDIO-2026-12-08-'): continue
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    if h not in _vistos: _vistos.add(h); ent.append(p)
exa = sorted({os.path.basename(p): p for p in todos if os.path.basename(p).startswith('AUDIO-2026-12-08-')}.values())
assert not set(map(os.path.basename, ent)) & set(map(os.path.basename, exa))
log('ENTRENAMIENTO', len(ent), 'EXAMEN', len(exa))
if len(ent) < 20 or len(exa) != 10: raise SystemExit('faltan audios')
def carga(p): return librosa.load(p, sr=16000, mono=True)[0].astype(np.float32)
def trozos(a, sr=16000, maximo=28.0, minimo=18.0):
    out, i, n, w = [], 0, len(a), int(0.1 * sr)
    while n - i > maximo * sr:
        ini, fin = i + int(minimo * sr), i + int(maximo * sr)
        e = [float(np.sum(a[j:j + w] ** 2)) for j in range(ini, fin - w, w)]
        corte = ini + int(np.argmin(e)) * w
        out.append(a[i:corte]); i = corte
    out.append(a[i:]); return [t for t in out if len(t) > sr * 0.5]
salida = {'tecnica': 'destilacion large-v3 -> turbo con pseudoetiquetas + LoRA', 'entorno': {'python': platform.python_version(), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
          'sha256_ent': {os.path.relpath(p, '/kaggle/input'): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in ent},
          'sha256_exa': {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in exa}, 'transcripciones': {}, 'perdidas': {}}
assert len(set(salida['sha256_ent'].values())) == len(ent)
assert not set(salida['sha256_ent'].values()) & set(salida['sha256_exa'].values())
wav_exa = {os.path.basename(p): carga(p) for p in exa}
piezas = [t for p in ent for t in trozos(carga(p))][:400]
log('TROZOS_ENTRENAMIENTO', len(piezas), 'segundos', round(sum(len(t) for t in piezas) / 16000, 1))
# 2) Alumno
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
from peft import LoraConfig, get_peft_model
MAESTRO, BASE = 'openai/whisper-large-v3', 'openai/whisper-large-v3-turbo'
proc = WhisperProcessor.from_pretrained(BASE)
proc.tokenizer.set_prefix_tokens(language='spanish', task='transcribe')
def cauce(model, p=proc):
    model.eval(); model.generation_config.do_sample = False
    return pipeline('automatic-speech-recognition', model=model, tokenizer=p.tokenizer, feature_extractor=p.feature_extractor, torch_dtype=torch.float16, device=0, chunk_length_s=30)
GK = {'language': 'spanish', 'task': 'transcribe', 'num_beams': 5}
def transcribe(model):
    asr = cauce(model)
    return {n: asr({'raw': w, 'sampling_rate': 16000}, generate_kwargs=GK)['text'] for n, w in wav_exa.items()}
t0 = time.time()
pm = WhisperProcessor.from_pretrained(MAESTRO); pm.tokenizer.set_prefix_tokens(language='spanish', task='transcribe')
mm = WhisperForConditionalGeneration.from_pretrained(MAESTRO, torch_dtype=torch.float16).to('cuda')
am = cauce(mm, pm)
etiquetas = [am({'raw': t, 'sampling_rate': 16000}, generate_kwargs=GK)['text'].strip() for t in piezas]
GK1 = dict(GK, num_beams=1)
voraz = [am({'raw': t, 'sampling_rate': 16000}, generate_kwargs=GK1)['text'].strip() for t in piezas]
import re as _re
def _n(x): return _re.sub(r'[^\w\s]', '', x.lower()).split()
def _wer(r, h):
    r, h = _n(r), _n(h); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            t = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, p + (r[i - 1] != h[j - 1])); p = t
    return d[len(h)] / max(1, len(r))
_antes = len(etiquetas)
etiquetas = [e if (e and _wer(e, v) <= 0.10) else '' for e, v in zip(etiquetas, voraz)]
log('FILTRO', 'descartados', sum(1 for e in etiquetas if not e), 'de', _antes)
salida['transcripciones']['maestro-large-v3-haz5'] = {n: am({'raw': w, 'sampling_rate': 16000}, generate_kwargs=GK)['text'] for n, w in wav_exa.items()}
pares = [(t, e) for t, e in zip(piezas, etiquetas) if e]
log('MAESTRO seg', round(time.time() - t0, 1), 'etiquetas', len(pares), 'vacias', len(piezas) - len(pares))
del mm, am; gc.collect(); torch.cuda.empty_cache()
m = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float16).to('cuda')
salida['transcripciones']['base-turbo-haz5'] = transcribe(m)
del m; gc.collect(); torch.cuda.empty_cache(); log('BASE ok')
feats = [proc.feature_extractor(t, sampling_rate=16000, return_tensors='pt').input_features[0] for t, _ in pares]
labs = [proc.tokenizer(e).input_ids for _, e in pares]
keep = [i for i, l in enumerate(labs) if len(l) <= 448]
log('DESCARTADAS_LARGAS', len(labs) - len(keep))
feats = [feats[i] for i in keep]; labs = [labs[i] for i in keep]
for semilla in (0, 1, 2):
    random.seed(semilla); np.random.seed(semilla); torch.manual_seed(semilla); torch.cuda.manual_seed_all(semilla)
    m = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32).to('cuda')
    m.config.forced_decoder_ids = None; m.config.use_cache = False
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    m = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, target_modules=['q_proj', 'v_proj'], lora_dropout=0.05, bias='none'))
    m.train()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
    esc = torch.amp.GradScaler('cuda'); dsid = m.config.decoder_start_token_id; perd = []
    for ep in range(5):
        orden = list(range(len(feats))); random.shuffle(orden); tot = 0.0
        for k in range(0, len(orden), 4):
            ix = orden[k:k + 4]
            x = torch.stack([feats[i] for i in ix]).to('cuda')
            L = max(len(labs[i]) for i in ix)
            y = torch.full((len(ix), L), -100, dtype=torch.long)
            for j, i in enumerate(ix): y[j, :len(labs[i])] = torch.tensor(labs[i])
            if (y[:, 0] == dsid).all(): y = y[:, 1:]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = m(input_features=x, labels=y.to('cuda')).loss
            opt.zero_grad(); esc.scale(loss).backward(); esc.step(opt); esc.update(); tot += float(loss) * len(ix)
        perd.append(round(tot / len(feats), 4))
    salida['perdidas'][str(semilla)] = perd; log('SEMILLA', semilla, 'perdida_por_epoca', perd)
    m = m.merge_and_unload().half(); m.config.use_cache = True
    salida['transcripciones'][f'alumno-lora-s{semilla}'] = transcribe(m)
    del m, opt; gc.collect(); torch.cuda.empty_cache()
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
datos = json.dumps(salida, ensure_ascii=False).encode()
k = AESGCM.generate_key(bit_length=256); iv = os.urandom(12)
pub = serialization.load_pem_public_key(PUB.encode())
sobre = {'version': 1, 'sha256_llave_publica': hashlib.sha256(PUB.strip().encode() + b'\n').hexdigest(), 'sha256_claro': hashlib.sha256(datos).hexdigest(),
         'clave': base64.b64encode(pub.encrypt(k, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))).decode(),
         'iv': base64.b64encode(iv).decode(), 'cifrado': base64.b64encode(AESGCM(k).encrypt(iv, datos, None)).decode()}
json.dump(sobre, open('/kaggle/working/sobre.json', 'w'))
log('SOBRE', len(sobre['cifrado'])); log('FIN')
