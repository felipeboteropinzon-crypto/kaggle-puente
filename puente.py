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
  relanzar REF           baja el cuaderno tal cual y lo vuelve a subir: corre una versión nueva
                         con el mismo código, datos y acelerador (gasta cuota de GPU de Kaggle)
"""
import json, os, re, subprocess, sys, tempfile

REF_OK = re.compile(r"^[A-Za-z0-9_-]{1,64}/[A-Za-z0-9_.-]{1,100}$")
MAX_VERSIONES, MAX_CIFRAS, MAX_JSON_MB = 40, 300, 5
AVISO_CUOTA = ("La página de Kaggle da 30 h de GPU por semana; la API no da el total semanal "
               "correcto, así que disponible = 30 h menos las usadas.")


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
            fila = {"ref": ref, "titulo": getattr(x, "title", ""),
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

    # --- Sonda del id de sesión (13 dic 2026). Solo imprime nombres de campos, números y estados.
    def _crudo(self, url, cuerpo, extra=None):
        import requests
        tok = secretos()[0]
        h = {"Authorization": "Bearer " + tok, "Content-Type": "application/json",
             "Accept": "application/json, text/event-stream"}
        h.update(extra or {})
        r = requests.post(url, json=cuerpo, headers=h, timeout=60)
        try:
            txt = r.text
            if "text/event-stream" in r.headers.get("Content-Type", ""):
                datos = [l[5:].strip() for l in txt.splitlines() if l.startswith("data:")]
                txt = datos[-1] if datos else "{}"
            js = json.loads(txt)
        except Exception:
            js = None
        return r.status_code, js, r.headers

    def sonda_sesion(self, ref, version):
        u, s = ref_valida(ref)
        vl = etiqueta(version)
        out = {}
        base = "https://api.kaggle.com/v1/kernels.KernelsApiService/"
        q = {"userName": u, "kernelSlug": s, "versionLabel": vl}
        for nombre in ("GetKernelSessionStatus", "GetKernel"):
            try:
                c, js, _ = self._crudo(base + nombre, q)
                out["api_" + nombre] = {"http": c, "campos": _esqueleto(js)}
            except Exception as e:
                out["api_" + nombre] = type(e).__name__
        try:
            c, js, h = self._crudo("https://www.kaggle.com/mcp", {"jsonrpc": "2.0", "id": 1,
                "method": "initialize", "params": {"protocolVersion": "2025-06-18",
                "capabilities": {}, "clientInfo": {"name": "puente", "version": "1"}}})
            sid = h.get("Mcp-Session-Id")
            ex = {"Mcp-Session-Id": sid} if sid else {}
            self._crudo("https://www.kaggle.com/mcp", {"jsonrpc": "2.0",
                        "method": "notifications/initialized"}, ex)
            for i, herr in enumerate(("get_notebook_session_status", "get_notebook_info"), 2):
                c, js, _ = self._crudo("https://www.kaggle.com/mcp", {"jsonrpc": "2.0", "id": i,
                    "method": "tools/call", "params": {"name": herr, "arguments": {"request": {
                        "userName": u, "kernelSlug": s, "versionLabel": vl, "hasVersionLabel": True}}}}, ex)
                campos = _esqueleto(js)
                for parte in ((js or {}).get("result") or {}).get("content") or []:
                    try:
                        campos.update({"texto." + k: v for k, v in _esqueleto(json.loads(parte.get("text") or "")).items()})
                    except Exception:
                        pass
                out["mcp_" + herr] = {"http": c, "campos": campos}
        except Exception as e:
            out["mcp"] = type(e).__name__
        kid = None
        try:
            kid = self.meta(ref).get("id")
        except Exception:
            pass
        for svc in ("kernels.KernelsService/ListKernelVersions",
                    "kernels.LegacyKernelsService/ListKernelVersions",
                    "kernels.KernelsService/ListKernelSessions"):
            try:
                c, js, _ = self._crudo("https://www.kaggle.com/api/i/" + svc,
                                       {"kernelId": kid, "pageSize": 50})
                out["web_" + svc] = {"http": c, "campos": _esqueleto(js)}
            except Exception as e:
                out["web_" + svc] = type(e).__name__
        return out

    def sonda_web(self, ref, version=""):
        kid = self.meta(ref).get("id")
        out = {}
        url = "https://www.kaggle.com/api/i/kernels.KernelsService/ListKernelSessions"
        for i, cuerpo in enumerate(({}, {"pageSize": 100}, {"kernelId": kid, "pageSize": 100},
                                    {"includeCompleted": False}, {"kernelIds": [kid]})):
            try:
                c, js, _ = self._crudo(url, cuerpo)
                out[f"cuerpo{i}"] = {"pide": sorted(cuerpo), "http": c, "campos": _esqueleto(js)}
            except Exception as e:
                out[f"cuerpo{i}"] = type(e).__name__
        return out

    def sonda_logs(self, ref, version=""):
        import requests
        from urllib.parse import urlsplit
        u, s = ref_valida(ref)
        tok = secretos()[0]
        h = {"Authorization": "Bearer " + tok, "Content-Type": "application/json"}
        base = "https://api.kaggle.com/v1/kernels.KernelsApiService/"

        def cifras_ruta(url):
            return re.findall(r"\d{6,}", urlsplit(url or "").path)

        out = {}
        for v in [x for x in (version or "28,30,31,32,33").split(",") if x.strip()]:
            fila = {}
            q = {"userName": u, "kernelSlug": s, "versionLabel": etiqueta(v)}
            try:
                r = requests.post(base + "GetKernelSessionLogsStream", json=dict(q, waitForLogsUrlSeconds=0),
                                  headers=h, timeout=40, allow_redirects=False, stream=True)
                fila["logs"] = {"http": r.status_code, "tipo": r.headers.get("Content-Type", ""),
                                "cifras_location": cifras_ruta(r.headers.get("Location"))}
                r.close()
            except Exception as e:
                fila["logs"] = type(e).__name__
            try:
                r = requests.post(base + "ListKernelSessionOutput", json=q, headers=h, timeout=40)
                js = r.json() if "json" in r.headers.get("Content-Type", "") else {}
                fila["salida"] = {"http": r.status_code, "n": len(js.get("files") or []),
                                  "cifras_url": sorted({c for f in (js.get("files") or [])[:20]
                                                        for c in cifras_ruta(f.get("url"))})}
            except Exception as e:
                fila["salida"] = type(e).__name__
            try:
                r = requests.post(base + "DownloadKernelOutput", json={"ownerSlug": u, "kernelSlug": s,
                                  "versionNumber": int(v)}, headers=h, timeout=40, allow_redirects=False)
                fila["descarga"] = {"http": r.status_code, "cifras_location": cifras_ruta(r.headers.get("Location"))}
            except Exception as e:
                fila["descarga"] = type(e).__name__
            out["v" + v.strip()] = fila
        return out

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


def _esqueleto(x, prefijo="", acc=None):
    """Nombres de campos con números enteros y estados; nunca textos libres ni direcciones."""
    acc = {} if acc is None else acc
    if len(acc) >= 150:
        return acc
    if isinstance(x, dict):
        for k, v in x.items():
            _esqueleto(v, f"{prefijo}.{k}" if prefijo else str(k), acc)
    elif isinstance(x, list):
        for i, v in enumerate(x[:40]):
            _esqueleto(v, f"{prefijo}[{i}]", acc)
    elif isinstance(x, bool) or x is None:
        acc[prefijo] = x
    elif isinstance(x, (int, float)):
        acc[prefijo] = x
    elif isinstance(x, str):
        clave = prefijo.lower()
        if re.fullmatch(r"\d{1,15}", x) or any(w in clave for w in ("status", "estado", "code", "message", "error", "slug", "time", "date", "version", "type")) and len(x) < 200:
            acc[prefijo] = x
        else:
            acc[prefijo] = "<texto>"
    return acc


def _numeros(x, prefijo, acc):
    if len(acc) >= MAX_CIFRAS * 2:
        return
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        acc[prefijo] = x
    elif isinstance(x, dict):
        for k, v in x.items():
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
            if op == "cuadernos":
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
            elif op == "cifras":
                res = p.cifras(ref)
            elif op == "cancelar":
                res = p.cancelar(ref, va)
            elif op == "sesion":
                res = {"version": va, "id_sesion": p.id_sesion(ref, va)}
            elif op == "sonda_logs":
                res = p.sonda_logs(ref, va)
            elif op == "sonda_web":
                res = p.sonda_web(ref, va)
            elif op == "sonda_sesion":
                res = p.sonda_sesion(ref, va)
            elif op == "relanzar":
                res = p.relanzar(ref)
            else:
                raise ValueError("operación desconocida")
            doc = {"operacion": op, "ref": ref, "ok": True, "resultado": res}
        except Exception as e:
            doc = {"operacion": op, "ref": ref, "ok": False, "error": type(e).__name__}
    texto = tapar(json.dumps(doc, ensure_ascii=False, indent=2, default=str))
    print("PUENTE_RESULTADO_INICIO")
    print(texto[:30000])
    print("PUENTE_RESULTADO_FIN")
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
