# NeuroScope

Laboratorio local de inspección e interpretabilidad de Transformers. Ejecuta Qwen2.5-0.5B-Instruct en PyTorch CPU FP32 con WebGL2 para la visualización y una alternativa 2D.

## Entrenar y observar

Abre **Entrenar** después de cargar Qwen. El ajuste LoRA (adaptación de bajo rango) guarda los cambios fuera del modelo original. Prueba el ejemplo de Nébora, selecciona un paso y compara la misma respuesta con el modelo base. Abre **Mapas** para recorrer una inferencia en circuito, órbita o historial.

[Guía, límites y resultados de la prueba con Qwen](docs/validation/002-lora.md)

## Windows

Requiere Python 3.11 o 3.12 y Node compatible con Vite 7. El equipo de desarrollo usa Python 3.11.9, Node 26.13.0 y npm 11.20.0. Ejecuta estos comandos desde el workspace.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File setup.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File download-model.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File start.ps1 -Open
```

La URL es **http://127.0.0.1:8765**. El parámetro de PowerShell aplica solo al proceso del comando. Para otro puerto, usa `-Port` tanto en `start.ps1` como en `stop.ps1`.

1. Pulsa **Cargar Qwen local**. También puedes abrir **Modelos** para importar un checkpoint Safetensors.
2. Selecciona un bloque y un tensor. El mapa muestra una muestra uniforme cuyas celdas apuntan a coordenadas reales. Consulta valores exactos y estadísticas bajo demanda en el inspector.
3. Pulsa **Ejecutar**. **STANDARD** guarda residuales de todos los bloques y atención de la capa seleccionada. Usa **RESEARCH** para Q/K/V, normalizaciones y activaciones MLP de esa capa. **LIGHT** conserva resúmenes de activación y logits.
4. **Pausar** controla la reproducción. **Stop** solicita terminar el forward en curso en su límite cooperativo. Retrocede por la traza, avanza por capas o tokens y abre las trazas guardadas desde **Trazas**.
5. Explora distribuciones y proyecciones en **Atención**, **Activaciones** y **Logit Lens**. El laboratorio de intervención compara la distribución del siguiente token y verifica la restauración. LTDM alinea posiciones o spans tokenizados y calcula distancias en el espacio residual.

Los archivos de ejecución quedan en `data/`. Las rutas locales de modelo son relativas a `data/models`. Las descargas de Hugging Face quedan asociadas a una revisión. La aplicación sirve frontend, API y WebSocket desde el mismo origen en loopback.

## Comandos

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File doctor.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File test.ps1 -Real -Browser
powershell.exe -NoProfile -ExecutionPolicy Bypass -File benchmark.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File stop.ps1
```

Las pruebas con `-Browser` requieren Chrome instalado. Los modelos diminutos de pytest son fixtures locales. Los tests marcados `pretrained` usan el checkpoint descargado.

`NEUROSCOPE_THREADS` ajusta los hilos de PyTorch y `NEUROSCOPE_RAM_GIB` el presupuesto previo a carga y captura. Los valores predeterminados son 4 hilos y 16 GiB. La cuota de trazas es 1 GiB.

Consulta el [estado](PROJECT_STATE.md), la [arquitectura](ARCHITECTURE.md) y el [registro de validación](docs/validation/001-local.md) para capacidades y límites.
