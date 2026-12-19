"""Puente a Kaggle (12 dic 2026). Corre SOLO en GitHub Actions de este repo, lanzado a mano.

Este repositorio es PÚBLICO: todo lo que se imprime aquí se ve en internet.
Por eso solo imprime estados, cifras y nombres de archivos; nunca registros de ejecución,
contenido de cuadernos ni la llave. La llave (secreto KAGGLE_API_TOKEN) nunca se imprime:
GitHub la tapa y además este programa la reemplaza por *** en todo lo que escribe.

Operaciones:
  cuadernos              cuadernos propios (ref, título, última corrida)
  cuota                  horas de GPU usadas en la semana y fecha de renovación
  estado REF [V]         estado de la última versión (o de la versión V)
  versiones REF A B      estado de las versiones A..B (máximo 40)
  meta REF [V]           GPU/TPU, internet, tipo de máquina y n.º de fuentes de la versión
  salidas REF            cuántos archivos dejó la última corrida y los nombres .json/.csv
  cifras REF             solo los valores numéricos de los .json de salida (máximo 300)
  cancelar REF "28,30"   cancela esas versiones si están en QUEUED o RUNNING y relee el estado
  sesion REF V           id de sesión (scriptVersionId) de la versión V
  agregar_metricas REF   arreglo puntual de la sonda ASR v3: guarda su JSON como archivo y la corre
  relanzar REF           baja el cuaderno tal cual y lo vuelve a subir: corre una versión nueva
                         con el mismo código, datos y acelerador (gasta cuota de GPU de Kaggle)
"""
import json, os, re, subprocess, sys, tempfile

REF_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}/[A-Za-z0-9_.-]{1,100}$")
MAX_VERSIONES, MAX_CIFRAS, MAX_JSON_MB = 40, 300, 5
AVISO_CUOTA = ("La página de Kaggle da 30 h de GPU por semana; la API no da el total semanal "
               "correcto, así que disponible = 30 h menos las usadas.")


ANCLA_METRICAS = ("log('JSON', json.dumps({'veredicto': v, 'n_audios': N, 'candidatos': res}, ensure_ascii=False)); "
                  "log('FIN')")
NUEVO_METRICAS = ("log('JSON', json.dumps({'veredicto': v, 'n_audios': N, 'candidatos': res}, ensure_ascii=False))\n"
                  "_m = '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'; json.dump({'veredicto': v, "
                  "'n_audios': N, 'candidatos': res}, open(os.path.join(_m, 'metricas_asr_real_v3.json'), 'w'), "
                  "ensure_ascii=False); log('METRICAS', os.path.join(_m, 'metricas_asr_real_v3.json'))\n"
                  "log('FIN')")


def secretos():
    return [v for k in ("KAGGLE_API_TOKEN", "KAGGLE_KEY") if (v := os.environ.get(k)) and len(v) >= 6]


def tapar(texto):
    for s in secretos():
        texto = texto.replace(s, "***")
    return texto


def ref_valida(ref):
    if not REF_OK.match(ref or ""):
        raise ValueError("ref inválida: debe ser usuario/cuaderno")
    return ref.split("/")


def etiqueta(v):
    v = str(v).strip()
    if not v.isdigit():
        raise ValueError("la versión debe ser un número")
    return f"v{v}"


class Puente:
    def __init__(self, api, cliente):
        self.api, self.k = api, cliente

    def _t(self):
        from kagglesdk.kernels.types import kernels_api_service as t
        return t

    def cuadernos(self):
        lista = self.api.kernels_list(mine=True, page_size=100, sort_by="dateRun") or []
        filas = []
        for x in lista:
            ref = getattr(x, "ref", "")
            import hashlib
            publico = re.fullmatch(r"[^/]+/notebook[0-9a-f]{10}", ref or "") or ref == os.environ.get("REF", "").strip()
            fila = {"ref": ref if publico else "cuaderno-" + hashlib.sha256(ref.encode()).hexdigest()[:10],
                    "ultima_corrida": str(getattr(x, "last_run_time", ""))}
            try:
                fila.update(self.estado(ref))
            except Exception as e:
                fila["estado"] = "error: " + type(e).__name__
            filas.append(fila)
        return filas

    def meta(self, ref, version=""):
        t = self._t()
        u, s = ref_valida(ref)
        r = t.ApiGetKernelRequest()
        r.user_name, r.kernel_slug = u, s
        if version:
            r.version_label = etiqueta(version)
        m = self.k.kernels.kernels_api_client.get_kernel(r).metadata
        return {"id": getattr(m, "id", None), "url": getattr(m, "url", None),
                "version_actual": getattr(m, "current_version_number", None),
                "ultima_corrida": str(getattr(m, "last_run_time", "")),
                "gpu": getattr(m, "enable_gpu", None), "tpu": getattr(m, "enable_tpu", None),
                "internet": getattr(m, "enable_internet", None),
                "maquina": str(getattr(m, "machine_shape", None)),
                "n_conjuntos": len(list(getattr(m, "dataset_data_sources", []) or [])),
                "n_cuadernos_fuente": len(list(getattr(m, "kernel_data_sources", []) or []))}

    def cuota(self):
        t = self._t()
        r = self.k.kernels.kernels_api_client.get_accelerator_quota_statistics(
            t.ApiGetAcceleratorQuotaStatisticsRequest())
        usado = getattr(getattr(r, "gpu_quota", None), "time_used", None)
        horas = round(usado.total_seconds() / 3600, 2) if hasattr(usado, "total_seconds") else None
        return {"gpu_horas_usadas": horas, "renueva_utc": str(getattr(r, "quota_refresh_time", "")),
                "nota": AVISO_CUOTA}

    def estado(self, ref, version=""):
        t = self._t()
        u, s = ref_valida(ref)
        r = t.ApiGetKernelSessionStatusRequest()
        r.user_name, r.kernel_slug = u, s
        if version:
            r.version_label = etiqueta(version)
        resp = self.k.kernels.kernels_api_client.get_kernel_session_status(r)
        st = getattr(resp, "status", None)
        fallo = getattr(resp, "failure_message", "") or ""
        return {"estado": getattr(st, "name", str(st)), "hay_mensaje_de_fallo": bool(fallo)}

    def versiones(self, ref, a, b):
        a, b = int(a), int(b)
        if a < 1 or b < a or b - a + 1 > MAX_VERSIONES:
            raise ValueError(f"rango inválido (máximo {MAX_VERSIONES} versiones)")
        filas = []
        for v in range(a, b + 1):
            try:
                filas.append({"version": v, **self.estado(ref, v)})
            except Exception as e:
                filas.append({"version": v, "error": type(e).__name__})
        return filas

    def _archivos(self, ref):
        t = self._t()
        u, s = ref_valida(ref)
        r = t.ApiListKernelSessionOutputRequest()
        r.user_name, r.kernel_slug = u, s
        resp = self.k.kernels.kernels_api_client.list_kernel_session_output(r)
        return [getattr(f, "file_name", "") or "" for f in (getattr(resp, "files", None) or [])]

    def salidas(self, ref):
        nombres = self._archivos(ref)
        por_tipo = {}
        for n in nombres:
            ext = os.path.splitext(n)[1].lower() or "(sin extensión)"
            por_tipo[ext] = por_tipo.get(ext, 0) + 1
        return {"total": len(nombres), "por_tipo": por_tipo,
                "json_csv": sorted(n for n in nombres if n.lower().endswith((".json", ".csv")))[:100]}

    def cifras(self, ref):
        ref_valida(ref)
        out, cifras = tempfile.mkdtemp(), {}
        self.api.kernels_output(ref, out, file_pattern=r".*\.json$", force=True, quiet=True)
        for raiz, _, nombres in os.walk(out):
            for n in sorted(nombres):
                ruta = os.path.join(raiz, n)
                if not n.lower().endswith(".json"):  # Kaggle baja también el .log de la corrida
                    continue
                if os.path.getsize(ruta) > MAX_JSON_MB * 1024 * 1024:
                    continue
                try:
                    with open(ruta, encoding="utf-8") as f:
                        datos = json.load(f)
                except Exception:
                    continue
                _numeros(datos, os.path.relpath(ruta, out), cifras)
        return {"cantidad": len(cifras), "cifras": dict(list(cifras.items())[:MAX_CIFRAS])}


    def id_sesion(self, ref, version):
        """Id de la sesión (scriptVersionId) de una versión. La API pública no lo da directo;
        la descarga de salidas responde con una redirección cuya ruta lo lleva (13 dic 2026)."""
        import requests
        from urllib.parse import urlsplit
        u, s = ref_valida(ref)
        r = requests.post("https://api.kaggle.com/v1/kernels.KernelsApiService/DownloadKernelOutput",
                          json={"ownerSlug": u, "kernelSlug": s, "versionNumber": int(etiqueta(version)[1:])},
                          headers={"Authorization": "Bearer " + secretos()[0],
                                   "Content-Type": "application/json"},
                          timeout=40, allow_redirects=False)
        ids = sorted(set(re.findall(r"\d{6,}", urlsplit(r.headers.get("Location") or "").path)))
        if r.status_code not in (301, 302, 303, 307, 308) or len(ids) != 1:
            raise ValueError("no se pudo leer el id de sesión de esa versión")
        return int(ids[0])

    def cancelar(self, ref, versiones):
        """Cancela solo versiones en QUEUED o RUNNING, una por una, y vuelve a leer su estado."""
        t = self._t()
        lista = [x.strip() for x in str(versiones).split(",") if x.strip()]
        if not lista or len(lista) > 20:
            raise ValueError("indica de 1 a 20 versiones separadas por coma")
        filas = []
        for v in lista:
            fila = {"version": int(etiqueta(v)[1:])}
            try:
                antes = self.estado(ref, v)["estado"]
                fila["antes"] = antes
                if antes not in ("QUEUED", "RUNNING"):
                    fila["accion"] = "no se toca: no está en cola ni corriendo"
                else:
                    sid = self.id_sesion(ref, v)
                    fila["id_sesion"] = sid
                    r = t.ApiCancelKernelSessionRequest()
                    r.kernel_session_id = sid
                    resp = self.k.kernels.kernels_api_client.cancel_kernel_session(r)
                    fila["mensaje_kaggle"] = getattr(resp, "error_message", "") or ""
                    fila["despues"] = self.estado(ref, v)["estado"]
            except Exception as e:
                fila["error"] = type(e).__name__
            filas.append(fila)
        return filas

    def agregar_metricas(self, ref):
        """Arreglo puntual (13 dic 2026): la sonda ASR real v3 solo imprimía su JSON en el registro;
        se le agrega una línea que lo guarda como archivo .json de salida, y se vuelve a correr.
        El código del cuaderno nunca se imprime: solo huellas sha256 y si el cambio aplicó."""
        import hashlib, glob
        ref_valida(ref)
        d = tempfile.mkdtemp()
        baja = subprocess.run(["kaggle", "kernels", "pull", ref, "-p", d, "-m"],
                              capture_output=True, text=True, timeout=300)
        if baja.returncode != 0:
            return {"ok": False, "paso": "bajar el cuaderno", "codigo": baja.returncode}
        fuentes = [p for p in glob.glob(os.path.join(d, "*")) if p.endswith((".ipynb", ".py"))]
        if len(fuentes) != 1:
            return {"ok": False, "paso": "encontrar el código", "archivos": len(fuentes)}
        ruta = fuentes[0]
        texto = open(ruta, encoding="utf-8").read()
        antes = hashlib.sha256(texto.encode()).hexdigest()

        def cambiar(src):
            if src.count(ANCLA_METRICAS) != 1 or "metricas_asr_real_v3.json" in src:
                return None
            linea = next(l for l in src.splitlines() if ANCLA_METRICAS in l)
            if linea != linea.lstrip() or not re.search(r"^import [^\n]*\bos\b", src, re.M):
                return None  # el ancla debe estar sin sangría y la sonda debe importar os
            nuevo = src.replace(ANCLA_METRICAS, NUEVO_METRICAS)
            compile(nuevo, "sonda", "exec")
            return nuevo

        sondas = {}

        def cambiar_empaquetada(src):
            """Celda de tools/empaquetar_cola.py del cerebro: gzip+base64 del ejecutor de cola, que lleva
            las sondas en un diccionario también comprimido. Se abre, se cambia la sonda y se vuelve a cerrar."""
            import gzip, base64
            m = re.fullmatch(r"\s*import gzip,base64;exec\(gzip\.decompress\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\)\.decode\(\)\)\s*", src)
            if not m:
                return None
            codigo = gzip.decompress(base64.b64decode(m.group(1))).decode()
            p = re.search(r"b64decode\(('([A-Za-z0-9+/=]+)')\)", codigo)
            if not p:
                return None
            S = json.loads(gzip.decompress(base64.b64decode(p.group(2))).decode())
            cambios = 0
            for i, (nombre, cod) in enumerate(S.items()):
                nombre_pub = nombre if re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", nombre) else f"sonda{i}"
                sondas[nombre_pub] = {"sha256_antes": hashlib.sha256(cod.encode()).hexdigest()}
                n = cambiar(cod)
                if n is not None:
                    S[nombre], cambios = n, cambios + 1
                    sondas[nombre_pub]["sha256_despues"] = hashlib.sha256(n.encode()).hexdigest()
            if cambios != 1:
                return None
            carga = base64.b64encode(gzip.compress(json.dumps(S).encode(), 9)).decode()
            codigo = codigo.replace(p.group(1), repr(carga), 1)
            return ("import gzip,base64;exec(gzip.decompress(base64." + "b64decode('"
                    + base64.b64encode(gzip.compress(codigo.encode(), 9)).decode() + "')).decode())")

        if ruta.endswith(".ipynb"):
            nb = json.loads(texto)
            hechos, codigo = 0, []
            for c in nb.get("cells", []):
                if c.get("cell_type") != "code":
                    continue
                src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                nuevo = cambiar(src) or cambiar_empaquetada(src)
                if nuevo is not None:
                    c["source"], hechos, src = nuevo, hechos + 1, nuevo
                codigo.append(src)
            if hechos != 1:
                return {"ok": False, "paso": "aplicar el cambio", "celdas_cambiadas": hechos, "sha256_antes": antes, "sondas": sondas}
            open(ruta, "w", encoding="utf-8").write(json.dumps(nb, ensure_ascii=False, indent=1))
            despues = hashlib.sha256("\n".join(codigo).encode()).hexdigest()
        else:
            nuevo = cambiar(texto)
            if nuevo is None:
                return {"ok": False, "paso": "aplicar el cambio", "sha256_antes": antes}
            open(ruta, "w", encoding="utf-8").write(nuevo)
            despues = hashlib.sha256(nuevo.encode()).hexdigest()
        sube = subprocess.run(["kaggle", "kernels", "push", "-p", d],
                              capture_output=True, text=True, timeout=300)
        linea = next((l for l in (sube.stdout or "").splitlines() if "version" in l.lower()), "")
        m = re.search(r"version\s+(\d+)", linea, re.I)
        return {"ok": sube.returncode == 0, "tipo": os.path.splitext(ruta)[1], "sondas": sondas,
                "sha256_antes": antes, "sha256_codigo_despues": despues,
                "version_nueva": int(m.group(1)) if m else None, "codigo": sube.returncode}

    def huella(self, ref):
        """Qué código tiene el cuaderno, sin mostrarlo: huella sha256 por celda y si trae ciertas marcas."""
        import hashlib, glob
        ref_valida(ref)
        d = tempfile.mkdtemp()
        baja = subprocess.run(["kaggle", "kernels", "pull", ref, "-p", d, "-m"],
                              capture_output=True, text=True, timeout=300)
        if baja.returncode != 0:
            return {"ok": False, "codigo": baja.returncode}
        fuentes = [p for p in glob.glob(os.path.join(d, "*")) if p.endswith((".ipynb", ".py"))]
        if len(fuentes) != 1:
            return {"ok": False, "archivos": len(fuentes)}
        texto = open(fuentes[0], encoding="utf-8").read()
        celdas = [texto]
        if fuentes[0].endswith(".ipynb"):
            celdas = [c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                      for c in json.loads(texto).get("cells", []) if c.get("cell_type") == "code"]
        marcas = ("log('JSON'", "json.dump(", "/kaggle/working", "@@", "FIN", "SMOKE", "def log",
                  "exec(", "/kaggle/input", "!", "%run", "subprocess", "base64", "http", "import ", "zlib", "open(")
        filas = []
        for c in celdas:
            filas.append({"sha256": hashlib.sha256(c.encode()).hexdigest(),
                          "sha256_sin_espacios_finales": hashlib.sha256(c.strip().encode()).hexdigest(),
                          "lineas": c.count("\n") + 1, "caracteres": len(c),
                          "marcas": {k: c.count(k) for k in marcas}})
        return {"tipo": os.path.splitext(fuentes[0])[1], "celdas": filas}

    def mcp_prueba(self):
        """Prueba el MCP oficial de Kaggle (https://www.kaggle.com/mcp) con la llave KGAT en la cabecera
        Authorization: Bearer. Solo devuelve el código HTTP, cuántas herramientas hay y sus nombres."""
        import requests
        url, t = "https://www.kaggle.com/mcp", secretos()[0]
        cab = {"Authorization": "Bearer " + t, "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}

        def llamar(cuerpo, extra=None):
            r = requests.post(url, headers={**cab, **(extra or {})}, json=cuerpo, timeout=60)
            datos = None
            if "event-stream" in r.headers.get("Content-Type", ""):
                for l in r.text.splitlines():
                    if l.startswith("data:"):
                        try:
                            datos = json.loads(l[5:])
                        except Exception:
                            pass
            else:
                try:
                    datos = r.json()
                except Exception:
                    pass
            return r, datos

        r, d = llamar({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                       "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "puente", "version": "1"}}})
        sid = r.headers.get("Mcp-Session-Id")
        extra = {"Mcp-Session-Id": sid} if sid else {}
        if sid:
            llamar({"jsonrpc": "2.0", "method": "notifications/initialized"}, extra)
        r2, d2 = llamar({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, extra)
        nombres = sorted(x.get("name", "") for x in ((d2 or {}).get("result") or {}).get("tools", []))
        r3, d3 = llamar({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                         "params": {"name": "get_accelerator_quota", "arguments": {"request": {}}}}, extra)
        res3 = (d3 or {}).get("result") or {}
        return {"http_inicio": r.status_code, "http_lista": r2.status_code, "herramientas": len(nombres),
                "nombres": nombres, "http_cuota": r3.status_code,
                "cuota_ok": bool(res3) and not res3.get("isError"),
                "error_cuota": (d3 or {}).get("error", {}).get("message", "")[:80] if d3 else ""}

    def auditable(self, ref):
        """¿La salida .json trae lo que exige tools/auditor_resultado.py del cerebro? Solo sí/no por requisito."""
        ref_valida(ref)
        out = tempfile.mkdtemp()
        self.api.kernels_output(ref, out, file_pattern=r".*\.json$", force=True, quiet=True)
        filas = []
        for raiz, _, nombres in os.walk(out):
            for n in sorted(nombres):
                if not n.lower().endswith(".json"):
                    continue
                ruta = os.path.join(raiz, n)
                if os.path.getsize(ruta) > MAX_JSON_MB * 1024 * 1024:
                    continue
                try:
                    d = json.load(open(ruta, encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(d, dict):
                    continue
                c = d.get("candidatos", {}) if isinstance(d.get("candidatos"), dict) else {}
                req = {"referencias": bool(d.get("referencias")), "referencia_dudosa": "referencia_dudosa" in d,
                       "n_audios_10_o_mas": isinstance(d.get("n_audios"), int) and d["n_audios"] >= 10}
                for k, v in c.items():
                    v = v if isinstance(v, dict) else {}
                    k = k if re.fullmatch(r"[A-Za-z0-9_\-]{1,20}", str(k)) else "candidato"
                    req[k + "_hipotesis"] = bool(v.get("hipotesis"))
                    req[k + "_mediana"] = v.get("mediana") is not None
                    req[k + "_wer_sin_peor"] = "wer_sin_peor_audio_INFORMATIVO" in v
                    if k != "C0":
                        req[k + "_ic983_dif"] = "ic983_dif" in v
                filas.append({"archivo": n, "completo": all(req.values()), "requisitos": req})
        return {"archivos": len(filas), "detalle": filas}

    def mcp_descubrir(self):
        """Qué autenticación anuncia el MCP oficial a un cliente sin llave (datos públicos de OAuth)."""
        import requests
        res = {}
        for u in ("https://www.kaggle.com/.well-known/oauth-protected-resource",
                  "https://www.kaggle.com/.well-known/oauth-protected-resource/mcp",
                  "https://www.kaggle.com/.well-known/oauth-authorization-server"):
            try:
                r = requests.get(u, timeout=30)
                j = r.json() if "json" in r.headers.get("Content-Type", "") else {}
                res[u.rsplit(".well-known/", 1)[1]] = {"http": r.status_code, **{k: j.get(k) for k in (
                    "resource", "authorization_servers", "issuer", "authorization_endpoint", "token_endpoint",
                    "registration_endpoint", "scopes_supported", "code_challenge_methods_supported") if k in j}}
            except Exception as e:
                res[u] = type(e).__name__
        cab = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        for nombre, cuerpo in (("inicio_sin_llave", {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "x", "version": "1"}}}),
                ("llamada_sin_llave", {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
                "name": "get_accelerator_quota", "arguments": {"request": {}}}})):
            r = requests.post("https://www.kaggle.com/mcp", headers=cab, json=cuerpo, timeout=30)
            res[nombre] = {"http": r.status_code, "www_authenticate": r.headers.get("WWW-Authenticate", "")[:300],
                           "texto": re.sub(r"\s+", " ", r.text)[:200]}
        return res

    # Por herramienta, solo estos campos salen al registro público (lista de permitidos, no de prohibidos).
    MCP_CAMPOS = {"get_accelerator_quota": None,  # None = solo números y booleanos
                  "get_notebook_session_status": {"status"},
                  "list_notebook_session_output": {"fileName", "file_name", "size", "totalBytes"},
                  "list_notebook_files": {"fileName", "file_name", "name", "size"}}

    def mcp(self, herramienta, argumentos):
        """Llama una herramienta de LECTURA del MCP oficial de Kaggle con la llave KGAT.
        Solo las de MCP_CAMPOS, y de cada respuesta solo sus campos permitidos (cancelar va por `cancelar`)."""
        import requests
        if herramienta not in self.MCP_CAMPOS:
            raise ValueError("herramienta no permitida en el puente público")
        permitidos = self.MCP_CAMPOS[herramienta]
        args = json.loads(argumentos or "{}")
        url = "https://www.kaggle.com/mcp"
        cab = {"Authorization": "Bearer " + secretos()[0], "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}

        def leer(r, ident):
            for l in r.text.splitlines():
                if l.startswith("data:"):
                    try:
                        d = json.loads(l[5:])
                    except Exception:
                        continue
                    if d.get("id") == ident:
                        return d
            try:
                d = r.json()
                return d if d.get("id") == ident else {}
            except Exception:
                return {}

        r = requests.post(url, headers=cab, timeout=60, json={
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18",
            "capabilities": {}, "clientInfo": {"name": "puente", "version": "1"}}})
        sid = r.headers.get("Mcp-Session-Id")
        if sid:
            cab["Mcp-Session-Id"] = sid
        requests.post(url, headers=cab, timeout=30, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        r = requests.post(url, headers=cab, timeout=120, json={
            "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": herramienta, "arguments": args}})
        d = leer(r, 2).get("result") or {}

        seguro = re.compile(r"[A-Za-z0-9_\-]{1,40}")
        cifra = re.compile(r"[0-9][0-9.:smhdTZ\- ]{0,30}")

        def tomar(x, abierto=False):
            """Lista de permitidos estricta: un texto solo sale bajo una clave permitida; las claves
            que no tienen forma de identificador no salen; sin lista, solo cifras."""
            if isinstance(x, dict):
                r = {}
                for k, v in x.items():
                    if not seguro.fullmatch(str(k)):
                        continue
                    if isinstance(v, (dict, list)):
                        y = tomar(v)
                        if y not in ({}, []):
                            r[k] = y
                    elif permitidos is None:
                        if isinstance(v, (int, float)) or (isinstance(v, str) and cifra.fullmatch(v)):
                            r[k] = v
                    elif k in permitidos:
                        r[k] = tomar(v, True)
                return r
            if isinstance(x, list):
                return [y for y in (tomar(v) for v in x[:100]) if y not in ({}, [], None)]
            if abierto and isinstance(x, (int, float)):
                return x
            if abierto and isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9_.\-/ ]{1,80}", x):
                return x
            return None if not abierto else "…"

        partes = []
        for c in d.get("content", []):
            try:
                partes.append(tomar(json.loads(c.get("text", ""))))
            except Exception:
                pass  # un texto que no es JSON (p. ej. un mensaje de error) no sale
        return {"http": r.status_code, "error": bool(d.get("isError")), "resultado": partes}

    def empujar(self, ref, carpeta, sha_esperado):
        """Sube un cuaderno NUEVO de CPU desde cuadernos/<carpeta>/ de este repositorio (19 dic 2026, orden de Pablo).
        Solo sube si el archivo de código tiene el sha256 esperado (el del examen sellado): lo que corre es
        exactamente lo sellado. Nunca GPU."""
        import hashlib
        ref_valida(ref)
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", carpeta or ""):
            raise ValueError("carpeta inválida")
        if not re.fullmatch(r"[0-9a-f]{12,64}", sha_esperado or ""):
            raise ValueError("falta el sha256 esperado del código")
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuadernos", carpeta)
        meta_ruta = os.path.join(base, "kernel-metadata.json")
        if not os.path.isfile(meta_ruta):
            raise ValueError("no existe esa carpeta de cuaderno")
        meta = json.load(open(meta_ruta, encoding="utf-8"))
        if meta.get("id") != ref:
            raise ValueError("el id del metadato no es el ref pedido")
        if str(meta.get("enable_gpu", "false")).lower() == "true" or str(meta.get("enable_tpu", "false")).lower() == "true":
            raise ValueError("este operador solo sube cuadernos de CPU")
        codigo = os.path.join(base, os.path.basename(str(meta.get("code_file", ""))))
        if not os.path.isfile(codigo):
            raise ValueError("falta el archivo de código")
        huella = hashlib.sha256(open(codigo, "rb").read()).hexdigest()
        if not huella.startswith(sha_esperado):
            return {"ok": False, "motivo": "el código no coincide con el sha256 esperado", "sha256_12": huella[:12]}
        sube = subprocess.run(["kaggle", "kernels", "push", "-p", base], capture_output=True, text=True, timeout=300)
        linea = next((l for l in (sube.stdout or "").splitlines() if "version" in l.lower()), "")
        m = re.search(r"version\s+(\d+)", linea, re.I)
        return {"ok": sube.returncode == 0, "version_nueva": int(m.group(1)) if m else None,
                "codigo": sube.returncode, "sha256_12": huella[:12]}

    def diagnostico(self, ref):
        """Qué pasó en la última corrida, sin exponer texto libre (19 dic 2026): solo las líneas @@ de la sonda
        con vocabulario fijo y cifras, y el nombre de la excepción final (nunca su mensaje ni rutas)."""
        ref_valida(ref)
        out = tempfile.mkdtemp()
        self.api.kernels_output(ref, out, force=True, quiet=True)
        logs = [os.path.join(r, n) for r, _, ns in os.walk(out) for n in ns if n.endswith(".log")]
        if not logs:
            return {"ok": False, "motivo": "no hay log descargable"}
        crudo = open(logs[0], encoding="utf-8", errors="replace").read()
        try:  # Kaggle guarda el log como lista JSON de trozos {"stream_name", "time", "data"}
            trozos = json.loads(crudo)
            crudo = "".join(t.get("data", "") for t in trozos if isinstance(t, dict))
        except ValueError:
            pass
        lineas = crudo.splitlines()
        fija = re.compile(r"@@ (?:ARCHIVOS|AUDIOS_DE_LOS_CONJUNTOS|SALTADOS|DUPLICADO|VACIO|SIN_PALABRAS|SHA|VEREDICTO|FIN)\b[A-Za-z0-9_ .:+<>=/%\-]{0,120}")
        sonda = [l.strip()[:160] for l in lineas if fija.fullmatch(l.strip())]
        marcos = [f"{m.group(1)}:{m.group(2)} {m.group(3)}" for l in lineas
                  if (m := re.fullmatch(r'\s*File "[^"]{0,150}?([A-Za-z0-9_.\-]{1,40})", line (\d{1,5}), in ([A-Za-z0-9_<>]{1,40})', l))]
        finales = [l.strip()[:160] for l in lineas if re.fullmatch(r"[A-Z][A-Za-z]*(?:Error|Exception): [A-Za-z0-9_ .:()'<>=/,\-\[\]]{1,140}", l.strip())]
        excepciones = re.findall(r"\b([A-Z][A-Za-z]+(?:Error|Exception|Exit|Interrupt)|MemoryError|Killed|OOM)\b", crudo[-6000:])
        return {"ok": True, "lineas_log": len(lineas), "caracteres": len(crudo), "lineas_sonda": sonda[-40:],
                "n_lineas_sonda": len(sonda), "excepciones_al_final": sorted(set(excepciones))[:8],
                "marcos_de_pila": marcos[-8:], "mensajes_de_error": finales[-4:],
                "menciona_memoria": bool(re.search(r"out of memory|MemoryError|Killed|oom", crudo[-6000:], re.I)),
                "menciona_tiempo": bool(re.search(r"time ?out|exceeded|time limit|9 ?hours|12 ?hours", crudo[-6000:], re.I))}

    def resultado(self, ref, archivo):
        """Devuelve el JSON de salida COMPLETO solo si es inocuo para un registro público (19 dic 2026):
        todo texto debe ser corto y sin frases (<= 40 caracteres, <= 4 palabras, solo letras, cifras y signos
        simples). Si algún valor parece texto libre (una transcripción, un nombre de archivo de audio), no sale
        ningún valor: solo las rutas de las claves que lo impidieron."""
        ref_valida(ref)
        if not ref.split("/")[1].startswith("dromeon-"):
            raise ValueError("solo cuadernos dromeon")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}_resultado\.json", archivo or ""):
            raise ValueError("el archivo debe llamarse algo_resultado.json")
        out = tempfile.mkdtemp()
        self.api.kernels_output(ref, out, file_pattern=re.escape(archivo), force=True, quiet=True)
        ruta = next((os.path.join(r, n) for r, _, ns in os.walk(out) for n in ns if n == archivo), None)
        if not ruta:
            return {"ok": False, "motivo": "la corrida no dejó ese archivo"}
        if os.path.getsize(ruta) > MAX_JSON_MB * 1024 * 1024:
            return {"ok": False, "motivo": "archivo demasiado grande"}
        datos = json.load(open(ruta, encoding="utf-8"))
        bloqueos = []
        simple = re.compile(r"[A-Za-z0-9_.:+<>=/%\-]+(?: [A-Za-z0-9_.:+<>=/%\-]+){0,3}")

        def revisar(x, ruta_clave):
            if isinstance(x, dict):
                for k, v in x.items():
                    if not (isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", k)):
                        bloqueos.append(ruta_clave + ".<clave libre>")
                    else:
                        revisar(v, ruta_clave + "." + k)
            elif isinstance(x, list):
                if len(x) > 5000:
                    bloqueos.append(ruta_clave + "[demasiados]")
                for i, v in enumerate(x[:5000]):
                    revisar(v, f"{ruta_clave}[{i}]")
            elif isinstance(x, str):
                if ruta_clave == "$.veredicto":  # frase fija escrita por el código sellado de la sonda
                    if len(x) > 120 or not re.fullmatch(r"[A-Za-z0-9 ().,;:+<>=/%\-]{1,120}", x):
                        bloqueos.append(ruta_clave)
                elif len(x) > 40 or not simple.fullmatch(x):
                    bloqueos.append(ruta_clave)
        revisar(datos, "$")
        if bloqueos:
            return {"ok": False, "motivo": "hay texto que podría ser libre; no se imprime", "claves": bloqueos[:30]}
        return {"ok": True, "archivo": archivo, "json": datos}

    def relanzar(self, ref):
        ref_valida(ref)
        d = tempfile.mkdtemp()
        baja = subprocess.run(["kaggle", "kernels", "pull", ref, "-p", d, "-m"],
                              capture_output=True, text=True, timeout=300)
        if baja.returncode != 0:
            return {"ok": False, "paso": "bajar el cuaderno", "codigo": baja.returncode}
        sube = subprocess.run(["kaggle", "kernels", "push", "-p", d],
                              capture_output=True, text=True, timeout=300)
        linea = next((l for l in (sube.stdout or "").splitlines() if "version" in l.lower()), "")
        m = re.search(r"version\s+(\d+)", linea, re.I)
        return {"ok": sube.returncode == 0, "version_nueva": int(m.group(1)) if m else None,
                "codigo": sube.returncode}



def _numeros(x, prefijo, acc):
    if len(acc) >= MAX_CIFRAS * 2:
        return
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        acc[prefijo] = x
    elif isinstance(x, dict):
        for i, (k, v) in enumerate(x.items()):
            k = str(k)
            if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", k):
                k = f"clave{i}"  # una clave con texto libre (p. ej. una frase) no sale al registro público
            _numeros(v, f"{prefijo}.{k}", acc)
    elif isinstance(x, list):
        for i, v in enumerate(x[:50]):
            _numeros(v, f"{prefijo}[{i}]", acc)


def main():
    op = os.environ.get("OPERACION", "").strip()
    ref = os.environ.get("REF", "").strip()
    va, vb = os.environ.get("VERSION_A", "").strip(), os.environ.get("VERSION_B", "").strip()
    if not secretos():
        print("Falta el secreto KAGGLE_API_TOKEN en este repositorio: no se consulta nada.")
        return 2
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        p = Puente(api, k)
        try:
            if op in ("cuadernos", "cola"):
                res = p.cuadernos()
            elif op == "cuota":
                res = p.cuota()
            elif op == "estado":
                res = p.estado(ref, va)
            elif op == "meta":
                res = p.meta(ref, va)
            elif op == "versiones":
                res = p.versiones(ref, va, vb)
            elif op == "salidas":
                res = p.salidas(ref)
            elif op in ("cifras", "metricas"):
                res = p.cifras(ref)
            elif op == "cancelar":
                res = p.cancelar(ref, va)
            elif op == "sesion":
                res = {"version": va, "id_sesion": p.id_sesion(ref, va)}
            elif op == "huella":
                res = p.huella(ref)
            elif op == "agregar_metricas":
                res = p.agregar_metricas(ref)
            elif op == "mcp":
                res = p.mcp(va, vb)
            elif op == "mcp_descubrir":
                res = p.mcp_descubrir()
            elif op == "mcp_prueba":
                res = p.mcp_prueba()
            elif op == "auditable":
                res = p.auditable(ref)
            elif op in ("relanzar", "lanzar"):
                res = p.relanzar(ref)
            elif op == "diagnostico":
                res = p.diagnostico(ref)
            elif op == "empujar":
                res = p.empujar(ref, va, vb)
            elif op == "resultado":
                res = p.resultado(ref, va)
            else:
                raise ValueError("operación desconocida")
            doc = {"operacion": op, "ref": ref, "ok": True, "resultado": res}
        except Exception as e:
            doc = {"operacion": op, "ref": ref, "ok": False, "error": type(e).__name__}
            if type(e) is ValueError and re.fullmatch(r"[a-záéíóúñ ]{1,80}", str(e)):
                doc["detalle"] = str(e)  # solo nuestros mensajes fijos en minúsculas
    grande = op == "resultado" and doc.get("ok")  # JSON completo y compacto: cortarlo lo rompería
    texto = tapar(json.dumps(doc, ensure_ascii=False, indent=None if grande else 2,
                             separators=(",", ":") if grande else None, default=str))
    if grande and len(texto) > 400000:
        texto = json.dumps({"operacion": op, "ref": ref, "ok": False, "error": "ResultadoDemasiadoGrande"})
    print("PUENTE_RESULTADO_INICIO")
    print(texto if grande else texto[:30000])
    print("PUENTE_RESULTADO_FIN")
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
