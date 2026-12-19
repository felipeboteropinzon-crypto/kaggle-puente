"""Sonda turno-real-es-v1b (19 dic 2026, correccion de la v1: ver abajo). Sonda turno-real-es-v1 (19 dic 2026): fin de turno con audios REALES de Pablo trotando.
Criterio SELLADO antes de medir: fabrica/examenes/turno_real_es_v1.md. CPU basta (no gasta GPU).
Conjuntos privados: felipebotero79/audios-prueba y felipebotero79/audios-jadeo-1-dic (montados en /kaggle/input).
Privacidad: no imprime texto ni audio; solo cifras y los 12 primeros caracteres del sha256 de cada archivo.
Prueba de humo local sin modelos ni audios: SMOKE=1 python3 sonda_turno_real_v1_kaggle.py
v1b = v1 + 4 cambios que NO tocan el criterio ni ningun umbral: (1) 'valido' sale como bool de Python (la v1 murio al
escribir el resultado con TypeError: Object of type bool is not JSON serializable, tras 35 min de transcripcion); (2) json con
default=_nativo; (3) PRESUPUESTO_S declarado; (4) marcador final '@@ FIN'. Nada de la medicion cambia."""
import glob, hashlib, json, os, subprocess, sys, time

import numpy as np


def log(*a):
    print('@@', *a, flush=True)


def _nativo(x):
    """json no sabe escribir tipos de numpy (bool_, int64, float64): se pasan a los de Python."""
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x).__name__)


PRESUPUESTO_S = 5400
SMOKE = os.environ.get('SMOKE') == '1'
SR, TRAMA = 16000, 0.03
PAUSA_MIN, A_TIEMPO_S, TOL, PROB_MIN, MIN_AUDIOS_E = 0.30, 2.0, 0.10, 0.5, 10
CONJUNTOS = ('audios-prueba', 'audios-jadeo-1-dic')
EXT = ('.m4a', '.wav', '.mp3', '.ogg', '.flac', '.aac', '.opus')
log('CRITERIO TURNO_REAL_ES_V1 (sellado en fabrica/examenes/turno_real_es_v1.md antes de medir): audios reales de Pablo; '
    'oraculo = palabras de faster-whisper large-v3 con probabilidad >= 0,5; pausa = hueco >= 0,30 s; fin = ultima palabra; '
    'toda toma antes del fin es interrupcion (F en pausas +-0,1 s; I fuera de pausa por minuto); E solo con >= 2,0 s de cola REAL '
    '(sin ruido fabricado), minimo 10 audios; S0 -45 dBFS + 700 ms; S1 suelo p10 3 s + 9 dB + 700 ms; S2 = S1 + 500 ms; '
    'VALIDEZ OR F=0 I=0, SIEMPRE F>=90, BORDE E<=20, >=20 pausas; APORTA F -10 pts con IC95 sup < 0, I <= vara+0,5/min y '
    'E >= vara-5 (E valida); PRODUCTO F<=15 (jadeo <=20), I<=0,5/min, E>=85, mediana <=0,9 s.')


# ---------- detectores causales ----------
def energia_db(x):
    n = int(SR * TRAMA)
    k = len(x) // n
    t = x[:k * n].reshape(k, n).astype(np.float64)
    return 10 * np.log10(np.mean(t ** 2, axis=1) + 1e-12)


def voz_fija(e, umbral=-45.0):
    return e > umbral


def voz_adaptativa(e, margen=9.0, ventana_s=3.0):
    w = int(ventana_s / TRAMA)
    v = np.zeros(len(e), dtype=bool)
    for i in range(len(e)):
        suelo = np.percentile(e[max(0, i - w):i + 1], 10)
        v[i] = e[i] > suelo + margen
    return v


def tomas(voz, espera_s):
    """Instantes (s) en que el sistema toma la palabra: tras `espera_s` sin voz, habiendo oído voz antes."""
    n_esp = max(1, int(round(espera_s / TRAMA)))
    out, oyo, sil = [], False, 0
    for i, v in enumerate(voz):
        if v:
            oyo, sil = True, 0
        elif oyo:
            sil += 1
            if sil == n_esp:
                out.append((i + 1) * TRAMA)
                oyo, sil = False, 0
    return out


# ---------- evaluación contra el oráculo ----------
def pausas_de(palabras):
    return [(a[1], b[0]) for a, b in zip(palabras, palabras[1:]) if b[0] - a[1] >= PAUSA_MIN]


def evaluar(tiempos, palabras):
    """Devuelve (pausas, pausas_cortadas, tomas_fuera_de_pausa, fin_a_tiempo, latencia o None).
    Toda toma antes del fin es una interrupción: dentro de una pausa (±TOL) la corta; fuera, cuenta aparte."""
    ps = pausas_de(palabras)
    fin = palabras[-1][1]
    antes = [t for t in tiempos if t < fin - TOL]
    cortadas = sum(1 for (a, b) in ps if any(a - TOL < t < b + TOL for t in antes))
    fuera = sum(1 for t in antes if not any(a - TOL < t < b + TOL for (a, b) in ps))
    despues = [t - fin for t in tiempos if t >= fin - TOL]
    lat = max(0.0, despues[0]) if despues else None
    return len(ps), cortadas, fuera, (lat is not None and lat <= A_TIEMPO_S), lat


def sistemas(x, palabras):
    e = energia_db(x)
    va = voz_adaptativa(e)
    fin = palabras[-1][1]
    voz_or = np.zeros(len(e), dtype=bool)
    for a, b in palabras:
        voz_or[int(a / TRAMA):int(b / TRAMA) + 1] = True
    return {'S0': tomas(voz_fija(e), 0.7), 'S1': tomas(va, 0.7), 'S2': tomas(va, 0.5),
            'OR': [fin + 0.2], 'SIEMPRE': tomas(voz_or, TRAMA), 'BORDE': [len(x) / SR]}  # final del audio que ven los sistemas


def cola_real_s(x, palabras):
    """Segundos de audio REAL de la nota después de la última palabra (no se fabrica ruido: evita el artefacto de V5)."""
    return len(x) / SR - palabras[-1][1]


def ic95_dif(filas, a, b, n=2000, semilla=0):
    """IC95 pareado por audio de F(a) - F(b), en puntos porcentuales."""
    rng = np.random.default_rng(semilla)
    idx = np.arange(len(filas))
    difs = []
    for _ in range(n):
        m = rng.choice(idx, len(idx))
        p = sum(filas[i]['n_pausas'] for i in m)
        if p == 0:
            continue
        difs.append(100.0 * (sum(filas[i][a]['cortadas'] for i in m) - sum(filas[i][b]['cortadas'] for i in m)) / p)
    return (float(np.percentile(difs, 2.5)), float(np.percentile(difs, 97.5))) if difs else (None, None)


def resumen(filas, s):
    p = sum(f['n_pausas'] for f in filas)
    c = sum(f[s]['cortadas'] for f in filas)
    minutos = sum(f['habla_s'] for f in filas) / 60.0
    con_e = [f for f in filas if f['cola_real_s'] >= A_TIEMPO_S]
    tope = A_TIEMPO_S + TRAMA  # sin respuesta dentro de la cola recortada: latencia censurada en el tope, no se quita
    lats = [tope if f[s]['lat'] is None else f[s]['lat'] for f in con_e]
    return {'F': round(100.0 * c / p, 2) if p else None, 'F_por_min': round(c / minutos, 2) if minutos else None,
            'I_por_min': round(sum(f[s]['fuera'] for f in filas) / minutos, 2) if minutos else None,
            'E': round(100.0 * sum(f[s]['a_tiempo'] for f in con_e) / len(con_e), 2) if con_e else None,
            'audios_E': len(con_e), 'lat_mediana': round(float(np.median(lats)), 3) if lats else None}


def veredicto(filas):
    sis = ['S0', 'S1', 'S2', 'OR', 'SIEMPRE', 'BORDE']
    r = {s: resumen(filas, s) for s in sis}
    jad = [f for f in filas if f['jadeo']]
    rj = {s: resumen(jad, s) for s in sis} if jad else {}
    total = sum(f['n_pausas'] for f in filas)
    e_valida = r['S0']['audios_E'] >= MIN_AUDIOS_E
    valido = (r['OR']['F'] == 0 and r['OR']['I_por_min'] == 0 and (r['SIEMPRE']['F'] or 0) >= 90 and total >= 20
              and (not e_valida or (r['OR']['E'] == 100 and (r['BORDE']['E'] or 0) <= 20)))
    out = {'resumen': r, 'jadeo': rj, 'pausas_total': total, 'audios': len(filas), 'valido': bool(valido),
           'E_valida': e_valida, 'aporta': {}, 'producto': {}}
    if not valido:
        out['veredicto'] = 'INCONCLUSO (validez del arnes o menos de 20 pausas)'
        return out
    for s in ('S1', 'S2'):
        lo, hi = ic95_dif(filas, s, 'S0')
        dif = r[s]['F'] - r['S0']['F']
        out['aporta'][s] = {'dif_F': round(dif, 2), 'ic95': [lo, hi],
                            'APORTA': bool(dif <= -10 and hi is not None and hi < 0
                                           and r[s]['I_por_min'] <= r['S0']['I_por_min'] + 0.5
                                           and e_valida and r[s]['E'] >= r['S0']['E'] - 5)}
    for s in ('S0', 'S1', 'S2'):
        fj = rj.get(s, {}).get('F')
        out['producto'][s] = bool(e_valida and r[s]['F'] <= 15 and (fj is None or fj <= 20) and r[s]['I_por_min'] <= 0.5
                                  and r[s]['E'] >= 85 and r[s]['lat_mediana'] is not None and r[s]['lat_mediana'] <= 0.9)
    gan = [s for s, v in out['aporta'].items() if v['APORTA']]
    if gan:
        out['veredicto'] = 'APORTA ' + ','.join(gan)
    elif not e_valida:
        out['veredicto'] = f'F e I medidos; E INCONCLUSA (menos de {MIN_AUDIOS_E} audios con 2 s de cola real): sin APORTA'
    else:
        out['veredicto'] = 'NO APORTA (ningun candidato supera la vara S0)'
    return out


def medir(audios):
    filas = []
    for nombre, x, palabras, jadeo, huella in audios:
        if not palabras or len(x) == 0:
            log('SIN_PALABRAS', huella)
            continue
        cola = cola_real_s(x, palabras)
        if cola >= A_TIEMPO_S:  # se recorta a 2,0 s + una trama tras la última palabra: el borde no delata el fin
            x = x[:int((palabras[-1][1] + A_TIEMPO_S + TRAMA) * SR)]
        fila = {'audio': huella, 'jadeo': jadeo, 'n_pausas': len(pausas_de(palabras)), 'cola_real_s': round(cola, 2),
                'habla_s': palabras[-1][1] - palabras[0][0]}
        for s, ts in sistemas(x, palabras).items():
            n, c, fuera, ok, lat = evaluar(ts, palabras)
            fila[s] = {'cortadas': c, 'fuera': fuera, 'a_tiempo': ok, 'lat': None if lat is None else round(lat, 3)}
        filas.append(fila)
    return filas


# ---------- datos ----------
def humo():
    """Audios sintéticos: 'palabras' = tonos con ruido; pausas reales de 0,4-1,2 s; un audio con 'jadeo' (ruido fuerte)."""
    rng = np.random.default_rng(1)
    out = []
    for k in range(6):
        t, sig, pal = 0.5, [rng.normal(0, 0.003, int(0.5 * SR))], []
        for w in range(8):
            d = rng.uniform(0.25, 0.6)
            n = int(d * SR)
            sig.append((0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / SR) + rng.normal(0, 0.003, n)).astype(np.float32))
            pal.append((t, t + d))
            t += d
            g = rng.uniform(0.4, 1.2) if w % 3 == 2 else rng.uniform(0.05, 0.15)
            sig.append(rng.normal(0, 0.003, int(g * SR)).astype(np.float32))
            t += int(g * SR) / SR
        if k < 4:
            sig.append(rng.normal(0, 0.003, int(2.5 * SR)).astype(np.float32))
        x = np.concatenate(sig).astype(np.float32)
        if k == 5:
            x = x + rng.normal(0, 0.03, len(x)).astype(np.float32)
        out.append((f'humo{k}', x, pal, k == 5, f'humo{k}'))
    return out


def reales():
    subprocess.run(f'{sys.executable} -m pip install -q faster-whisper 2>&1 | tail -1', shell=True)
    from faster_whisper import WhisperModel
    modelo = WhisperModel('large-v3', device='cpu', compute_type='int8')
    todas = sorted(p for p in glob.glob('/kaggle/input/**/*', recursive=True) if os.path.isfile(p))
    rutas = [p for p in todas if any(c in p.split(os.sep) for c in CONJUNTOS) and p.lower().endswith(EXT)]
    log('ARCHIVOS', len(todas), 'AUDIOS_DE_LOS_CONJUNTOS', len(rutas), 'SALTADOS', len(todas) - len(rutas))
    out, vistos = [], set()
    for ruta in rutas:
        huella = hashlib.sha256(open(ruta, 'rb').read()).hexdigest()
        if huella in vistos:
            log('DUPLICADO', huella[:12])
            continue
        vistos.add(huella)
        raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', ruta, '-ac', '1', '-ar', str(SR), '-f', 's16le', '-'],
                             capture_output=True).stdout
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if len(x) == 0:
            log('VACIO', huella[:12])
            continue
        t1 = time.time()
        segs, _ = modelo.transcribe(x, language='es', word_timestamps=True, vad_filter=False, beam_size=5)
        todas_p = [w for s in segs for w in (s.words or [])]
        palabras = [(w.start, w.end) for w in todas_p if (w.probability or 0) >= PROB_MIN]
        log('SHA', huella[:12], 'dur_s', round(len(x) / SR, 1), 'palabras', len(palabras),
            'descartadas_prob', len(todas_p) - len(palabras), 'seg_cpu', round(time.time() - t1, 1))
        out.append((os.path.basename(ruta), x, palabras, 'audios-jadeo-1-dic' in ruta.split(os.sep), huella[:12]))
    return out


if __name__ == '__main__':
    t0 = time.time()
    filas = medir(humo() if SMOKE else reales())
    v = veredicto(filas)
    v['segundos'] = round(time.time() - t0, 1)
    v['por_audio'] = filas
    log('RESULTADO', json.dumps(v, ensure_ascii=False, default=_nativo))
    log('VEREDICTO', v['veredicto'])
    with open('turno_real_es_v1_resultado.json', 'w') as f:
        json.dump(v, f, ensure_ascii=False, indent=1, default=_nativo)
    log('FIN')
