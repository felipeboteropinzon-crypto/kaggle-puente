"""Sonda copiar_sobre (Claude Duet, 19 dic 2026). Kaggle CPU. Copia SOLO sobre.json (cifrado) y cifras.json de la salida
de otro cuaderno (montado por kernel_sources) a una salida pequeña, para que el puente la pueda leer."""
import glob, shutil
def log(*a): print('@@', *a, flush=True)
n = 0
for patron in ('sobre.json', 'cifras.json', 'registro_e1.json'):
    for p in sorted(glob.glob(f'/kaggle/input/**/{patron}', recursive=True))[:1]:
        shutil.copy(p, '/kaggle/working/' + patron); n += 1
log('ARCHIVOS', n)
log('FIN')
