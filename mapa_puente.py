#!/usr/bin/env python3
"""Puente al proveedor de mapas (OpenFreeMap) desde GitHub Actions (salida libre a internet, gratis).
Operaciones: estado (estilo y TileJSON), teselas (elementos del mapa cerca de un punto, a JSON en salidas/).
Solo datos públicos del mapa; nada del usuario. Entradas por variables de entorno (sin interpolar en el shell)."""
import json, math, os, sys, urllib.request

TILEJSON = "https://tiles.openfreemap.org/planet"
ESTILO = "https://tiles.openfreemap.org/styles/liberty"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dromeon-mapa-puente/1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def tesela(lat, lon, z):
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def estado():
    st = json.loads(get(ESTILO)); tj = json.loads(get(TILEJSON))
    print(json.dumps({"capas": len(st.get("layers", [])), "teselas": tj.get("tiles"), "maxzoom": tj.get("maxzoom"), "atribucion": tj.get("attribution")}, ensure_ascii=False))


def teselas():
    lat, lon, rad = float(os.environ["LAT"]), float(os.environ["LON"]), float(os.environ.get("RADIO_M", "400"))
    z = 14
    if not (-85 < lat < 85 and -180 < lon < 180 and 10 <= rad <= 3000):
        sys.exit("entrada fuera de rango")
    import mapbox_vector_tile  # pip install mapbox-vector-tile
    tj = json.loads(get(TILEJSON)); plantilla = tj["tiles"][0]
    x, y = tesela(lat, lon, z)
    datos = get(plantilla.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y)))
    if datos[:2] == b"\x1f\x8b":
        import gzip; datos = gzip.decompress(datos)
    capas = mapbox_vector_tile.decode(datos)
    k = math.cos(math.radians(lat)); salida = {"centro": [lat, lon], "radio_m": rad, "z": z, "x": x, "y": y, "capas": {}}
    n = 2 ** z

    def lonlat(px, py, ext):
        lo = (x + px / ext) / n * 360 - 180
        la = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1 - py / ext) / n))))
        return la, lo

    def cerca(pts):
        return any(math.hypot((p[1] - lon) * 111320 * k, (p[0] - lat) * 110540) <= rad for p in pts)

    def anillos(g):
        t = g["type"]; c = g["coordinates"]
        if t == "Point": return [[c]]
        if t in ("LineString", "MultiPoint"): return [c]
        if t == "MultiLineString" or t == "Polygon": return list(c)
        if t == "MultiPolygon": return [r for pol in c for r in pol]
        return []

    for nombre, capa in capas.items():
        ext = capa.get("extent", 4096); fs = []
        for f in capa["features"]:
            rings = [[lonlat(p[0], p[1], ext) for p in r] for r in anillos(f["geometry"])]
            flat = [p for r in rings for p in r]
            if flat and cerca(flat):
                fs.append({"props": {kk: vv for kk, vv in f["properties"].items() if kk in ("class", "subclass", "name", "ref", "leisure", "sport")}, "tipo": f["geometry"]["type"], "anillos": [[[round(a, 7), round(b, 7)] for a, b in r] for r in rings]})
        if fs: salida["capas"][nombre] = fs
    os.makedirs("salidas", exist_ok=True)
    ruta = "salidas/teselas_%s.json" % os.environ.get("NOMBRE", "punto")
    json.dump(salida, open(ruta, "w"), ensure_ascii=False)
    print({k: len(v) for k, v in salida["capas"].items()}, ruta)
    for nombre in ("landuse", "landcover", "poi"):
        cl = sorted({str(f["props"].get("class")) + "/" + str(f["props"].get("subclass")) for f in salida["capas"].get(nombre, [])})
        print(nombre, cl)


if __name__ == "__main__":
    {"estado": estado, "teselas": teselas}[sys.argv[1]]()
