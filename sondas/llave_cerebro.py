"""Sonda llave_cerebro (Claude Duet, 19 dic 2026). Kaggle CPU. Crea un par de llaves RSA-3072 dentro de un cuaderno
PRIVADO: la privada se queda en la salida privada del cuaderno (la leen otros cuadernos privados por kernel_sources);
la pública se lee con la operación llave_publica del puente y sirve para cifrar el examen sellado de Dromeon."""
import subprocess, sys
def log(*a): print('@@', *a, flush=True)
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'cryptography'], capture_output=True, text=True); log('PIP', r.returncode)
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
k = rsa.generate_private_key(public_exponent=65537, key_size=3072)
open('/kaggle/working/llave_privada.pem', 'wb').write(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
open('/kaggle/working/llave_publica.pem', 'wb').write(k.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
log('FIN')
