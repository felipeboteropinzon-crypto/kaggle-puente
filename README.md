# kaggle-puente

Puente mínimo para consultar y relanzar cuadernos de Kaggle con GitHub Actions.

- Se lanza solo a mano (pestaña Actions → `kaggle` → Run workflow), y solo lo corre el dueño.
- Nunca corre en pull requests: un fork no llega al secreto.
- La llave vive en el secreto `KAGGLE_API_TOKEN` y nunca se imprime.
- Este repositorio es público: los registros solo muestran estados, cifras y nombres de archivos.

## Cancelar versiones en cola (13 dic 2026)

Operación `cancelar`, `ref` = `usuario/cuaderno`, `version_a` = lista `28,30,31`.
Solo toca versiones en `QUEUED` o `RUNNING`; lee el id de sesión de cada versión, pide la
cancelación a Kaggle y vuelve a leer el estado (queda `CANCEL_REQUESTED` y luego `CANCEL_ACKNOWLEDGED`).
La operación `sesion` da solo el id de sesión de una versión.
