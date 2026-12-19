"""Sonda sonda-qwen3-asr-v2-pista (19 dic 2026, Claude Duet): igual que v1 pero con la pista de vocabulario sellada del examen v2. Kaggle CPU, sin GPU.
Transcribe los audios del conjunto privado con Qwen3-ASR-1.7B (dos veces: control A/A) y Qwen3-ASR-0.6B (informativo),
float32, español fijo, decodificación voraz, de a un audio. Este archivo es PÚBLICO: no trae ningún texto privado.
Las transcripciones salen solo CIFRADAS (RSA-OAEP + AES-256-GCM) en sobre.json; la llave privada nunca sale de la sesión
que la creó. Al registro solo van estados, tiempos y conteos."""
import subprocess, sys, os, glob, json, time, hashlib, base64, platform
def log(*a): print('@@', *a, flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'qwen-asr==0.0.6', 'cryptography'], capture_output=True, text=True)
log('PIP', r.returncode)
import numpy as np, torch, librosa
from qwen_asr import Qwen3ASRModel
torch.manual_seed(0); torch.set_num_threads(os.cpu_count() or 4)
PISTA = 'Dromeon, ritmo, pulso, cadencia, kilometro.'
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
files = sorted(p for p in glob.glob('/kaggle/input/**/AUDIO-2026-12-08-*.m4a', recursive=True))
log('ARCHIVOS', len(files))
if not files: raise SystemExit('sin audios')
aud = {}
for p in files:
    n = os.path.basename(p)
    w = librosa.load(p, sr=16000, mono=True)[0].astype(np.float32)
    aud[n] = {'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest(), 'duracion_s': round(len(w) / 16000, 2), 'wav': w}
assert max(a['duracion_s'] for a in aud.values()) < 1200
log('DURACION_MAX_S', max(a['duracion_s'] for a in aud.values()))
corridas = [('qwen3-asr-1.7b', 'Qwen/Qwen3-ASR-1.7B', 'a'), ('qwen3-asr-1.7b', 'Qwen/Qwen3-ASR-1.7B', 'b'), ('qwen3-asr-0.6b', 'Qwen/Qwen3-ASR-0.6B', 'a')]
salida = {'sonda': 'sonda-qwen3-asr-v2-pista', 'pista': PISTA, 'entorno': {'python': platform.python_version(), 'torch': torch.__version__, 'cpu': os.cpu_count(), 'dtype': 'float32', 'idioma': 'Spanish', 'decodificacion': 'voraz (do_sample=False), lote 1'},
          'audios': {n: {k: v for k, v in a.items() if k != 'wav'} for n, a in aud.items()}, 'corridas': {}}
cargado = None
for nombre, repo, vuelta in corridas:
    if cargado != repo:
        m = None; t0 = time.time()
        m = Qwen3ASRModel.from_pretrained(repo, dtype=torch.float32, device_map='cpu', max_inference_batch_size=1, max_new_tokens=1024)
        gc = m.model.thinker.generation_config
        gc.do_sample = False; gc.num_beams = 1; gc.temperature = None; gc.top_p = None; gc.top_k = None
        assert not gc.do_sample and gc.num_beams == 1
        salida['entorno'][repo] = {'do_sample': gc.do_sample, 'num_beams': gc.num_beams, 'dtype': str(m.model.dtype)}
        cargado = repo; log('CARGADO', repo, round(time.time() - t0, 1), 'do_sample', gc.do_sample, 'num_beams', gc.num_beams, str(m.model.dtype))
    hyp, seg = {}, {}
    for n, a in aud.items():
        t0 = time.time()
        hyp[n] = m.transcribe(audio=(a['wav'], 16000), context=PISTA, language='Spanish')[0].text
        seg[n] = round(time.time() - t0, 2)
    clave = f'{nombre}:{vuelta}'
    salida['corridas'][clave] = {'repo': repo, 'transcripciones': hyp, 'segundos_cpu': seg}
    log('CORRIDA', clave, 'audios', len(hyp), 'seg_total', round(sum(seg.values()), 1), 'vacias', sum(1 for t in hyp.values() if not t.strip()))
iguales = sum(salida['corridas']['qwen3-asr-1.7b:a']['transcripciones'][n] == salida['corridas']['qwen3-asr-1.7b:b']['transcripciones'][n] for n in aud)
log('AA_IGUALES', iguales, 'de', len(aud))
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
log('SOBRE', len(sobre['cifrado']))
log('FIN')
