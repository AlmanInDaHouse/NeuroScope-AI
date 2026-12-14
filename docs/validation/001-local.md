# Validación local

Fecha de ejecución según el equipo, 14 de diciembre de 2026. La revisión de Qwen es `7ae557604adf67be50417f59c2c2f167def9a775`. SHA-256 verificado para `model.safetensors`: `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

| Criterio | Estado | Evidencia |
|---|---|---|
| A · Logits normales vs. instrumentados | PASS | Deltas máximos de 0 para el mismo forward y 1.23978×10⁻⁵ al comparar el forward completo con LM Head en una posición. Este último cambia la forma de la multiplicación. `rtol=1e-5, atol=1.5e-5` para esa comparación FP32. |
| B · Hooks pasivos | PASS | Igualdad exacta de logits en Qwen real para el mismo camino. Qwen y GPT-2 diminutos también pasan. |
| C · UI y PyTorch | PASS | Playwright compara el valor de la UI con el endpoint y pytest compara el endpoint con el parámetro PyTorch. |
| D · Coordenadas | PASS | Comparaciones del inspector y muestras uniformes con accesos directos. |
| E · Pesos compartidos | PASS | Embedding y LM Head comparten almacenamiento. Qwen real tiene 494 032 768 parámetros únicos y 24 bloques. |
| F · Logit Lens final | PASS | Delta máximo de 0 para la proyección final en Qwen preentrenado en la ejecución registrada. |
| G · Atención | PASS | Suma por query con `atol=1e-6` y triángulo causal superior igual a 0. Prueba real de RoPE y claves/valores nuevos con igualdad exacta en prefill y decode. |
| H · Reversibilidad | PASS | Seis tipos de intervención sobre fixtures de Qwen y GPT-2. Ablación real de cabeza con KL positiva y error de restauración 0. Igualdad exacta entre deltas almacenados y la resta de ambos resultados de vocabulario. |
| I · LTDM | PASS | Trayectoria ortogonal, vector cero, longitudes, ángulos, distancias y PCA conjunta con casos conocidos. También se ejecutaron dos prompts reales. |
| J · Replay | PASS | Frames WebSocket idénticos al registro JSON para modelos diminutos. Pausa, retroceso y replay del texto de Qwen en navegador. |
| K · Limpieza y repetición | PASS | Seis ejecuciones por fixture, logits idénticos, cero hooks en cada salida, aumento observado de RSS inferior a 64 MiB tras calentamiento. Benchmark real con ~3.06 GiB de pico RSS en el prompt corto y ~3.13 GiB en la prueba de 256 tokens de entrada y 32 de salida. |
| L · Errores y límites | PASS | Rechazo de path traversal y origen adverso, cancelación cooperativa de inferencia y validación de parámetros. |
| L · Cancelación de descarga real e importación incompatible en navegador | NOT RUN | Casos adicionales pendientes. |
| AMD NPU / ONNX / DirectML | BLOCKED | No hay runtime instalado. El driver NPU detectado es anterior al mínimo de la guía WinML consultada. |
| Modelos secundarios preentrenados | NOT RUN | Sólo se descargó Qwen 0.5B. GPT-2 diminuto se usó como fixture. |
| Hipótesis LTDM de aciertos/errores | NOT RUN | Se verificó el flujo experimental con ejemplos pequeños. La evidencia disponible no permite inferir capacidad predictiva. |

Las tolerancias de restauración son `atol=1e-6, rtol=1e-5`. El pico RSS y la cadencia GPU corresponden al equipo y la carga descritos en el [benchmark](../benchmarks/windows-cpu.md).

La suite incluye 12 casos de fixtures y contratos y 2 casos preentrenados. Playwright cubre dos recorridos con Chrome, incluidos arquitectura, renderizado WebGL, peso numérico, reproducción, herramientas de investigación y gestión de errores.

`setup.ps1`, `doctor.ps1`, `download-model.ps1` con caché, `start.ps1`, `stop.ps1`, `test.ps1 -Real -Browser` y `benchmark.ps1` se ejecutaron en Windows. Se verificaron arranque y cierre idempotentes. El entorno pasó `pip check`. La auditoría npm del lock final, con Vite 7.3.8 y esbuild 0.28.1, informó cero hallazgos.
