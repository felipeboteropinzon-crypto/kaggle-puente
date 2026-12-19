"""vad_silencio_19dic (Claude Duet, 19 dic 2026): quitar el texto inventado en silencios. CPU, faster-whisper int8.
Cuatro configuraciones fijadas ANTES de medir (prerregistro en el cerebro: fabrica/examenes/prerregistro_vad_19dic.md):
  C0 turbo sin VAD · C1 turbo con VAD Silero + condition_on_previous_text=False + hallucination_silence_threshold=2
  C2 large-v3 sin VAD · C3 large-v3 con lo mismo que C1. Haz 5, idioma es.
Mide en las 10 notas (examen asr-real-v3-lote-19dic) y en los 10 clips sin voz (señuelo). Transcripciones solo CIFRADAS."""
import subprocess, sys, os, glob, json, time, hashlib, base64, platform
def log(*a): print('@@', *a, flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faster-whisper==1.1.1', 'cryptography'], capture_output=True, text=True)
log('PIP', r.returncode)
assert r.returncode == 0
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
import numpy as np, librosa
REPOS = {'large-v3': 'Systran/faster-whisper-large-v3', 'large-v3-turbo': 'mobiuslabsgmbh/faster-whisper-large-v3-turbo'}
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
todos = sorted(glob.glob('/kaggle/input/**/AUDIO-2026-12-19-*.m4a', recursive=True))
exa = sorted({os.path.basename(p): p for p in todos if os.path.basename(p) >= 'AUDIO-2026-12-19-06-02'}.values())
sil = sorted({os.path.basename(p): p for p in todos if 'AUDIO-2026-12-19-05' <= os.path.basename(p) < 'AUDIO-2026-12-19-06-02'}.values())
log('SENUELO_CLIPS', len(sil)); log('ENTRENAMIENTO', 0, 'EXAMEN', len(exa))
if len(exa) != 10 or len(sil) != 10: raise SystemExit('faltan audios')
salida = {'tecnica': 'faster-whisper int8 CPU; VAD Silero + umbrales de no-voz', 'entorno': {'python': platform.python_version()},
          'sha256_exa': {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in exa + sil},
          'transcripciones': {}, 'segundos': {}}
CONF = {'C0-turbo-sinvad': ('large-v3-turbo', False), 'C1-turbo-vad': ('large-v3-turbo', True),
        'C2-largev3-sinvad': ('large-v3', False), 'C3-largev3-vad': ('large-v3', True)}
modelos = {}
for nombre, (mod, vad) in CONF.items():
    t0 = time.time()
    if mod not in modelos:
        log('FILTRO', 'bajando', mod)
        ruta = snapshot_download(REPOS[mod])
        log('FILTRO', 'cargando', mod)
        modelos.clear(); modelos[mod] = WhisperModel(ruta, device='cpu', compute_type='int8', cpu_threads=os.cpu_count() or 4)
    m = modelos[mod]
    opc = dict(language='es', beam_size=5, temperature=0.0)
    if vad:
        opc.update(vad_filter=True, condition_on_previous_text=False, hallucination_silence_threshold=2.0, no_speech_threshold=0.6)
    tr = {}
    log('FILTRO', 'transcribiendo', nombre)
    for p in exa + sil:
        audio = librosa.load(p, sr=16000, mono=True)[0].astype(np.float32)
        segs, _ = m.transcribe(audio, **opc)
        tr[os.path.basename(p)] = ' '.join(s.text.strip() for s in segs).strip()
    salida['transcripciones'][nombre] = tr
    salida['segundos'][nombre] = round(time.time() - t0, 1)
    log('CORRIDA', nombre, 'segundos', salida['segundos'][nombre], 'vacias_senuelo', sum(1 for p in sil if not tr[os.path.basename(p)]))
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
