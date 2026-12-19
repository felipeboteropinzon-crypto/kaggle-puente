"""Sonda memoria_cerebro (Claude Duet, 19 dic 2026). Kaggle CPU. Mide el pico de memoria (RSS) de los 4 modelos base con
contexto 2.048, como pide la regla 1 del examen sellado dromeon-cerebro-es-v1 (la comparación midió con 4.096).
Mismo llama.cpp, mismos GGUF Q4_K_M, mismos hilos; un pedido con un texto público de ~1.500 tokens. Sin examen."""
import os, re, subprocess, sys, time, json, glob, urllib.request
def log(*a): print('@@', *a, flush=True)
def sh(c, **k): return subprocess.run(c, shell=True, capture_output=True, text=True, **k)
r = sh(f'{sys.executable} -m pip install -q huggingface_hub'); log('PIP', r.returncode)
os.chdir('/tmp')
sh('git clone -q --depth 1 https://github.com/ggml-org/llama.cpp src && cd src && cmake -B b -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build b -j 4 --target llama-server >/dev/null')
BIN = '/tmp/src/b/bin'; log('CARGADO', 'llama.cpp', os.path.exists(BIN + '/llama-server'), sh('git -C /tmp/src rev-parse --short HEAD').stdout.strip())
from huggingface_hub import hf_hub_download
M = {"qwen35_2b": ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf"), "gemma4_e2b": ("unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-Q4_K_M.gguf"),
     "granite42_3b": ("ibm-granite/granite-4.2-3b-GGUF", "granite-4.2-3b-Q4_K_M.gguf"), "smollm3_3b": ("ggml-org/SmolLM3-3B-GGUF", "SmolLM3-Q4_K_M.gguf")}
TXT = ("El entrenamiento de resistencia mejora la capacidad aeróbica, la economía de carrera y la recuperación entre esfuerzos. " * 70)
res = {}
for n, (repo, f) in M.items():
    p = hf_hub_download(repo, f, local_dir='/tmp/m')
    srv = subprocess.Popen([f'{BIN}/llama-server', '-m', p, '-t', '4', '-c', '2048', '--jinja', '--port', '8080'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(300):
        try: urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2); break
        except Exception: time.sleep(2)
    try:
        req = urllib.request.Request('http://127.0.0.1:8080/v1/chat/completions', data=json.dumps({'messages': [{'role': 'user', 'content': TXT + ' Resume en una frase.'}], 'max_tokens': 64, 'temperature': 0}).encode(), headers={'Content-Type': 'application/json'})
        o = json.load(urllib.request.urlopen(req, timeout=900)); ntok = o.get('usage', {}).get('prompt_tokens', 0)
    except Exception as e:
        ntok = -1
    hwm = int(re.search(r'VmHWM:\s+(\d+)', open(f'/proc/{srv.pid}/status').read()).group(1))
    srv.terminate(); srv.wait(30); os.remove(p)
    res[n] = {'pico_rss_KiB': hwm, 'pico_rss_MB': round(hwm * 1024 / 1e6), 'tokens_prompt': ntok}
    log('CORRIDA', n, 'pico_MB', res[n]['pico_rss_MB'], 'pico_MiB', hwm // 1024, 'tokens', ntok)
json.dump(res, open('/kaggle/working/memoria_2048.json', 'w'))
log('FIN')
