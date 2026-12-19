"""Sonda cerebro_base_v1 (Claude Duet, 19 dic 2026). Kaggle CPU. Compara modelos base de Dromeon en el examen sellado
dromeon-cerebro-es-v1 con llama.cpp (Q4_K_M, temperatura 0, 256 tokens, sin pensamiento). Archivo PÚBLICO: el examen es
sintético; las respuestas salen solo cifradas en sobre.json."""
import base64, gzip, hashlib, json, os, platform, re, subprocess, sys, time, urllib.request, glob, zipfile
def log(*a): print('@@', *a, flush=True)
T0 = time.time()
def sh(c, **k): return subprocess.run(c, shell=True, capture_output=True, text=True, **k)
r = sh(f'{sys.executable} -m pip install -q huggingface_hub cryptography'); log('PIP', r.returncode)
B = "__DATOS_CIFRADOS__"
if B == '__DATOS_CIFRADOS__':
    raise SystemExit('el puente no inyecto los datos')
SHA = {"examen.json": "1184b8579656af71f92a621294285f73cfae34c86603282ba6199707176d8450", "senuelo.json": "63d7275206e61fab23a1919ebdfc30091386f6110a61d5a9ac7132548c84aeb4", "examen_cerebro.py": "71ac4dbd737c8eb82089bb06f00df4acba8e0fa08f3ad8981800db2231273c17"}
F = {}
for n, b in B.items():
    raw = gzip.decompress(base64.b64decode(b)); assert hashlib.sha256(raw).hexdigest() == SHA[n], n
    F[n] = raw; open('/kaggle/working/' + n, 'wb').write(raw)
log('ARCHIVOS', len(F), 'sha_ok')
sys.path.insert(0, '/kaggle/working'); import examen_cerebro as E
EX = json.loads(F['examen.json']); SEN = json.loads(F['senuelo.json'])
MODELOS = {"qwen35_2b": ["unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"], "gemma4_e2b": ["unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf"], "granite42_3b": ["ibm-granite/granite-4.2-3b-GGUF", "granite-4.2-3b-Q4_K_M.gguf"], "smollm3_3b": ["ggml-org/SmolLM3-3B-GGUF", "SmolLM3-Q4_K_M.gguf"]}
os.chdir('/kaggle/working')
# llama.cpp: binario oficial de la última versión para Ubuntu x64 CPU; si falla, compilar
BIN = None
try:
    rel = json.load(urllib.request.urlopen('https://api.github.com/repos/ggml-org/llama.cpp/releases/latest', timeout=60))
    a = [x for x in rel['assets'] if re.search(r'bin-ubuntu-x64\.(zip|tar\.gz)$', x['name'])][0]
    urllib.request.urlretrieve(a['browser_download_url'], 'll.pkg')
    if a['name'].endswith('.zip'): zipfile.ZipFile('ll.pkg').extractall('ll')
    else: sh('mkdir -p ll && tar xzf ll.pkg -C ll')
    BIN = os.path.dirname(sorted(glob.glob('ll/**/llama-server', recursive=True))[0]); sh(f'chmod +x {BIN}/*')
    log('CARGADO', 'llama.cpp', rel['tag_name'])
except Exception as e:
    log('CARGADO', 'binario_fallo', type(e).__name__)
if not BIN or sh(f'{BIN}/llama-server --version').returncode != 0:
    sh('git clone -q --depth 1 https://github.com/ggml-org/llama.cpp src && cd src && cmake -B b -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build b -j 4 --target llama-server llama-bench >/dev/null')
    BIN = 'src/b/bin'; log('CARGADO', 'llama.cpp', 'compilado', os.path.exists(BIN + '/llama-server'))
from huggingface_hub import hf_hub_download
def post(body):
    req = urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=600))
def sistema(modo, nombre):
    s = EX['sistemas'][EX['sistema_por_modo'][modo]]
    return ('/no_think\n' + s) if nombre.startswith('smollm3') else s
salida = {'sonda': 'cerebro_base_v1', 'examen': EX['id'], 'sha': SHA, 'entorno': {'python': platform.python_version(), 'cpu': os.cpu_count(), 'cuant': 'Q4_K_M', 'temperatura': 0, 'max_tokens': 256}, 'modelos': {}}
for nombre, (repo, archivo) in MODELOS.items():
    t = time.time()
    try:
        p = hf_hub_download(repo, archivo, local_dir='m')
    except Exception as e:
        log('CORRIDA', nombre, 'descarga_fallo', type(e).__name__); continue
    mb = round(os.path.getsize(p) / 1e6)
    bench = sh(f'{BIN}/llama-bench -m "{p}" -t 4 -p 512 -n 64 -r 2 -o json', timeout=3600)
    try:
        j = json.loads(bench.stdout); pp = [x['avg_ts'] for x in j if x.get('n_prompt', 0) > 0 and not x.get('n_gen')]; tg = [x['avg_ts'] for x in j if x.get('n_gen', 0) > 0]
    except Exception:
        pp, tg = [], []
    srv = subprocess.Popen([f'{BIN}/llama-server', '-m', p, '-t', '4', '-c', '4096', '--jinja', '--port', '8080'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        try:
            urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2); break
        except Exception:
            time.sleep(2)
    resp, tiempos, err = {}, {}, 0
    todos = [(it['id'], it['modo'], it['prompt']) for it in EX['items']] + [(it['id'], 'senuelo', it['prompt']) for it in SEN['items']]
    for iid, modo, prompt in todos:
        body = {'messages': [{'role': 'system', 'content': sistema(modo, nombre)}, {'role': 'user', 'content': prompt}], 'temperature': 0, 'max_tokens': 256,
                'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': True}
        try:
            o = post(body); resp[iid] = o['choices'][0]['message'].get('content') or ''
            tm = o.get('timings', {}); tiempos[iid] = [round(tm.get('prompt_ms', 0)), round(tm.get('predicted_per_second', 0), 2)]
        except Exception:
            resp[iid] = ''; err += 1
    # tiempo al primer token en frío con el mensaje de herramientas (sin caché), 3 veces
    frio = []
    for k in range(3):
        try:
            o = post({'messages': [{'role': 'system', 'content': sistema('herramientas', nombre)}, {'role': 'user', 'content': 'Empecemos un trote.'}], 'temperature': 0, 'max_tokens': 1, 'cache_prompt': False, 'chat_template_kwargs': {'enable_thinking': False}})
            frio.append(round(o.get('timings', {}).get('prompt_ms', 0)))
        except Exception:
            pass
    pico = 0
    try:
        pico = int(re.search(r'VmHWM:\s+(\d+)', open(f'/proc/{srv.pid}/status').read()).group(1)) // 1024
    except Exception:
        pass
    srv.terminate(); srv.wait(30)
    cal = E.calificar(EX, resp); sen = E.senuelo(SEN, resp)
    salida['modelos'][nombre] = {'repo': repo, 'archivo': archivo, 'MB': mb, 'pp512_tok_s': pp, 'tg64_tok_s': tg, 'pico_rss_MB': pico, 'ttft_frio_herramientas_ms': frio,
                                 'errores': err, 'puntaje': cal['puntaje'], 'ic95': cal['ic95'], 'por_categoria': cal['por_categoria'], 'formato_json_ok': cal['formato_json_ok'],
                                 'senuelo': sen['valor'], 'respuestas': resp, 'tiempos': tiempos, 'segundos': round(time.time() - t)}
    pc = cal['por_categoria']
    log('CORRIDA', nombre, 'puntaje', cal['puntaje'], 'ic95', cal['ic95'][0], cal['ic95'][1], 'senuelo', sen['valor'], 'formato', cal['formato_json_ok'], 'MB', mb, 'pico_MB', pico,
        'tg', (tg or [0])[0], 'pp', (pp or [0])[0], 'ttft_ms', (sorted(frio) or [0])[len(frio) // 2], 'errores', err, 'seg', round(time.time() - t))
    log('CORRIDA', nombre, 'cat', *[f"{k[:4]}:{v}" for k, v in pc.items()])
    sh(f'rm -f "{p}"')
nombres = list(salida['modelos'])
for i in range(len(nombres)):
    for j in range(i + 1, len(nombres)):
        a, b = nombres[i], nombres[j]
        pa = E.puntajes(EX, salida['modelos'][a]['respuestas']); pb = E.puntajes(EX, salida['modelos'][b]['respuestas'])
        ic = E.bootstrap(EX, pa, pb); ta = salida['modelos'][a]['puntaje']; tb = salida['modelos'][b]['puntaje']
        salida.setdefault('pares', {})[f'{a}-{b}'] = {'dif': round(ta - tb, 2), 'ic95_dif': ic}
        log('CORRIDA', 'par', a, b, 'dif', round(ta - tb, 2), 'ic95', ic[0], ic[1])
from cryptography.hazmat.primitives import serialization, hashes
from cryptography.hazmat.primitives.asymmetric import padding
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
PUB = "-----BEGIN PUBLIC KEY-----\nMIIBojANBgkqhkiG9w0BAQEFAAOCAY8AMIIBigKCAYEAnPXj2phLEadcAbHep09X\npwMxQOjsfgvmko1R0j4eaJak4He0Ccw6hIRJD1Bbrr/FpeouOmg6mi/8F3CTZ+gv\ncGiLyk4ntp+hmuvi0IZ4g3MI9dzDVRE82sDvHVuXzTY5zADRCQ2IBU+U8dkYuF/9\necGWvKolNoQx1q/R0JS3x9DSITTbEIW39sZKMUjuO4W4ynpbIO00IArNnPBbovaN\nVSEDw7/rwM21OpmskPIYESrNSH6McOlGlSPRCl8cemgvl3QNprLExSU+80c507Zr\nOX7FBmQMAH8SLWCf0sSYXeyDzz2xOYVtbRd5IuzxBlk/hru4cni7QTtN8YMkCiwy\nlzAX1bXLzkFY5zxGjvLI7m2xZp24PojBTLBdhNTevHz36dQtGx2hTp4s17gXRoyg\nTA217UYil3Od7UWkSaq9uyfsBv0FAOpfzMuj8YaKjUUjBT+PyquM/jd5W4GBfBWy\nQDFuV31IxdDriVZTMIA+hZVUKsLOta5ba0LeiaYaKPlhAgMBAAE=\n-----END PUBLIC KEY-----\n"
datos = json.dumps(salida, ensure_ascii=False).encode()
k = AESGCM.generate_key(bit_length=256); iv = os.urandom(12)
pub = serialization.load_pem_public_key(PUB.encode())
sobre = {'version': 1, 'sha256_llave_publica': hashlib.sha256(PUB.strip().encode() + b'\n').hexdigest(), 'sha256_claro': hashlib.sha256(datos).hexdigest(),
         'clave': base64.b64encode(pub.encrypt(k, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))).decode(),
         'iv': base64.b64encode(iv).decode(), 'cifrado': base64.b64encode(AESGCM(k).encrypt(iv, datos, None)).decode()}
json.dump(sobre, open('/kaggle/working/sobre.json', 'w'))
json.dump({n: {kk: v for kk, v in m.items() if kk in ('puntaje', 'ic95', 'senuelo', 'MB', 'pico_rss_MB', 'formato_json_ok')} for n, m in salida['modelos'].items()}, open('/kaggle/working/cifras.json', 'w'))
log('SOBRE', len(sobre['cifrado']))
log('FIN', round(time.time() - T0))
