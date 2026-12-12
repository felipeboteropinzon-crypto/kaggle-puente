# kaggle-puente

Puente mínimo para consultar y relanzar cuadernos de Kaggle con GitHub Actions.

- Se lanza solo a mano (pestaña Actions → `kaggle` → Run workflow), y solo lo corre el dueño.
- Nunca corre en pull requests: un fork no llega al secreto.
- La llave vive en el secreto `KAGGLE_API_TOKEN` y nunca se imprime.
- Este repositorio es público: los registros solo muestran estados, cifras y nombres de archivos.
