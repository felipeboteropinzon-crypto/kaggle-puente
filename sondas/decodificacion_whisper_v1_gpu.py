"""decodificacion-whisper-v1 (19 dic 2026, Claude Duet). Kaggle GPU. PÚBLICO: no trae ningún texto privado.
Mismo cauce de transcripción de destila v1; varios modelos y decodificaciones sobre los 10 audios del examen.
Transcripciones solo CIFRADAS en sobre.json."""
import subprocess, sys, os, glob, json, time, hashlib, base64, platform, gc
def log(*a): print('@@', *a, flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.57.6', 'cryptography'], capture_output=True, text=True)
log('PIP', r.returncode)
assert r.returncode == 0
import numpy as np, torch, librosa
assert torch.cuda.is_available(), 'sin GPU'
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline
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
exa = sorted(glob.glob('/kaggle/input/**/AUDIO-2026-12-08-*.m4a', recursive=True))
exa = sorted({os.path.basename(p): p for p in exa}.values())
log('ARCHIVOS', len(exa))
if len(exa) != 10: raise SystemExit('faltan audios')
wav = {os.path.basename(p): librosa.load(p, sr=16000, mono=True)[0].astype(np.float32) for p in exa}
salida = {'entorno': {'python': platform.python_version(), 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)},
          'sha256_exa': {os.path.basename(p): hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in exa}, 'transcripciones': {}, 'segundos': {}}
corridas = [('D0a', 'openai/whisper-large-v3', 1), ('D0b', 'openai/whisper-large-v3', 1), ('D1', 'openai/whisper-large-v3', 5),
            ('D2', 'openai/whisper-large-v3-turbo', 1), ('D3', 'openai/whisper-large-v3-turbo', 5), ('D4', 'openai/whisper-small', 5)]
cargado, m = None, None
for c, repo, haz in corridas:
    if cargado != repo:
        m = None; gc.collect(); torch.cuda.empty_cache()
        proc = WhisperProcessor.from_pretrained(repo); proc.tokenizer.set_prefix_tokens(language='spanish', task='transcribe')
        m = WhisperForConditionalGeneration.from_pretrained(repo, torch_dtype=torch.float16).to('cuda'); m.eval()
        m.generation_config.do_sample = False
        asr = pipeline('automatic-speech-recognition', model=m, tokenizer=proc.tokenizer, feature_extractor=proc.feature_extractor, torch_dtype=torch.float16, device=0, chunk_length_s=30)
        cargado = repo
    t0 = time.time()
    salida['transcripciones'][c] = {n: asr({'raw': w, 'sampling_rate': 16000}, generate_kwargs={'language': 'spanish', 'task': 'transcribe', 'num_beams': haz})['text'] for n, w in wav.items()}
    salida['segundos'][c] = round(time.time() - t0, 1)
    log('CORRIDA', c, repo, 'haz', haz, 'seg', salida['segundos'][c])
log('AA_IGUALES', sum(salida['transcripciones']['D0a'][n] == salida['transcripciones']['D0b'][n] for n in wav), 'de', len(wav))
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
