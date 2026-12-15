# Estado de NeuroScope

## Entrenamiento visual

Ajuste supervisado LoRA sobre Q y V en los últimos bloques de Qwen2 y Llama. Las vistas Circuito, Órbita e Historial muestran activaciones durante la inferencia y métricas por paso durante el entrenamiento. La comparación y el inspector de pesos usan instantáneas del paso elegido. El modo educativo se activa por defecto.

La [validación de entrenamiento](docs/validation/002-lora.md) recoge el piloto reproducible de Qwen en Linux y la comprobación en Windows 11 sobre el Ryzen AI 5 330. En Windows pasaron 18 pruebas de backend y tres recorridos Playwright. El ajuste real de tres pasos bajó la pérdida de 5,02709 a 4,45645 en CPU FP32. NeuroScope quedó abierto en Chrome en `http://127.0.0.1:8765` con Qwen cargado. Quedan pendientes la repetición de los 24 pasos en Windows, la evaluación con preguntas reservadas y controles de retención, y el ajuste con un checkpoint Llama real.

## Entrega anterior

H0–H3 se ejecutaron de extremo a extremo con Qwen2.5-0.5B-Instruct en este equipo. H4–H7 tienen incrementos operativos en la aplicación. H8 dispone de inventario y capacidades declaradas y usa CPU.

- Checkpoint local `Qwen--Qwen2.5-0.5B-Instruct/7ae557604adf67be50417f59c2c2f167def9a775`, Safetensors con SHA-256 verificado. Carga FP32, 24 bloques, 494 032 768 parámetros únicos, 14 cabezas Q y 2 KV. Los pesos originales siguen en el directorio de modelos.
- Arquitectura 3D y 2D, muestreo de heatmaps, inspección exacta por coordenadas, fragmentos, aliases y estadísticas. Prefill y decode con trazas persistentes, pausa de visualización, stop cooperativo, navegación por pasos y replay.
- Atención por capa capturada y cabeza, fila completa para entropía y conexiones, Logit Lens y activaciones por posición. RESEARCH en Qwen conserva RoPE y K/V nuevas del paso. Intervenciones sobre MLP, atención y pesos con prueba de restauración. LTDM por posiciones y spans, métricas en espacio original y PCA conjunta. Lotes JSONL/CSV reanudables con etiquetas, control exploratorio por longitud y dificultad y exportación.
- Una ejecución del prompt «¿Cuál es la capital de España?» produjo «La capital de España es Madrid.». El benchmark documentado midió alrededor de 3.06 GiB de pico RSS y la prueba de 256 tokens de entrada y 32 de salida midió 3.13 GiB. Chrome sobre Radeon 820M midió 60 FPS al girar la vista global y la matriz Q con 4096 puntos.
- Suite final PASS, 12 pruebas con fixtures/contratos, 2 con Qwen preentrenado y 2 recorridos Playwright. El servicio quedó iniciado en `http://127.0.0.1:8765` con Qwen cargado.

## Evidencia y decisiones

- Validación e incidencias de la suite en [docs/validation/001-local.md](docs/validation/001-local.md).
- Hardware y límites AMD en [docs/research/amd.md](docs/research/amd.md).
- Investigación de repositorios en [docs/research/referencias.md](docs/research/referencias.md). La decisión de arquitectura propia consta en [ADR 001](docs/adr/001-runtime-local.md).
- Revisiones de CPU, UI y benchmarks en [README.md](README.md) y [benchmark de Windows](docs/benchmarks/windows-cpu.md).
- Archivos principales `neuroscope/api.py`, `neuroscope/inference.py`, `neuroscope/research.py`, `neuroscope/ltdm.py`, `frontend/src/main.tsx` y `frontend/src/Scene.tsx`.

## Pendiente

La aplicación reconstruye la ventana K/V de una capa de Qwen a partir de las entradas nuevas registradas. El historial de intervenciones permite revisar y exportar deltas completos de logits y probabilidades en NPZ. Quedan por validar la atención de ventana deslizante y las capturas RoPE de otras arquitecturas. Los checkpoints secundarios preentrenados quedan sin descargar. La hipótesis de diferencias LTDM entre aciertos y errores todavía requiere un estudio confirmatorio. La NPU, DirectML y ONNX GenAI quedan pendientes de un runtime compatible.

**Pendientes de la entrega anterior.** Validar el adaptador Llama con una fixture local del mismo formato que SmolLM2, con comprobación de dimensiones, GQA y paridad de logits sin descargar otro checkpoint. Después ejecutar el protocolo confirmatorio LTDM sobre un dataset etiquetado y organizado por grupos.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File start.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File test.ps1 -Real -Browser
powershell.exe -NoProfile -ExecutionPolicy Bypass -File benchmark.ps1
```
