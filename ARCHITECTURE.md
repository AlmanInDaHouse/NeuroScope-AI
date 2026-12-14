# Arquitectura local

| Módulo | Responsabilidad |
|---|---|
| `registry.py` | Caché por revisión, catálogo local, progreso y cancelación de descarga. |
| `model.py` | Carga Safetensors, estimación de memoria, adaptadores Qwen2/Llama/GPT-2, índice de parámetros y almacenamiento compartido. |
| `inference.py` | Prefill, decode con KV cache, greedy, registro ordenado de pre/post hooks y captura selectiva. |
| `trace.py` | Metadatos versionados, un JSON y un NPZ por paso, escritura atómica del índice visible y cuotas. |
| `tensors.py` | Coordenadas y muestras reales. Estadística exacta de momentos, normas y extremos por bloques. Histogramas y percentiles usan hasta 65 536 índices uniformes. |
| `research.py` | Proyecciones Logit Lens, intervenciones reversibles, análisis LTDM y lotes persistentes. |
| `ltdm.py` | Métricas en el espacio original y PCA conjunta en float64 para la vista. |
| `api.py` | Contratos HTTP, streaming WebSocket acotado por pasos, guardas de loopback y exclusión mutua del motor. |
| `frontend/src/` | Selección en Zustand, controles de reproducción, visualización React Three Fiber y paneles en React estricto. |

El motor admite una operación exclusiva de inferencia, carga, proyección o intervención. REST controla el ciclo de vida y WebSocket envía sólo frames de metadatos. Cada socket avanza un cursor sobre los pasos ya persistidos. Los puntos 3D reutilizan la geometría de un cubo y su buffer de instancias. Los clips de parámetros y activaciones se consultan por demanda. Las transiciones de atención y MLP proceden de puntos observados. Las aristas de la escena representan la secuencia conceptual de bloques.

## Procedencia

`REAL` identifica parámetros, salidas y metadatos extraídos del runtime. `DERIVED` indica normas, softmax, histogramas, PCA y comparaciones. `CONCEPTUAL` identifica la disposición gráfica de los módulos. `SIMULATED` se reserva para fixtures o docencia sintética y queda fuera de las sesiones de aplicación actuales. `UNAVAILABLE` indica ausencia de captura o soporte.

El perfil RESEARCH guarda componentes de la capa seleccionada además de los residuales. Qwen expone las proyecciones Q/K/V previas a RoPE, coseno y seno, y las claves y valores nuevos de la caché. La query rotada se reconstruye con la misma operación de Transformers y se etiqueta DERIVED. La ventana K/V se reconstruye con las entradas nuevas guardadas, validando la longitud contra el contador de la caché. Las matrices de atención son probabilidades eager posteriores a la máscara causal. Los pesos MLP por neurona conservan el eje real de entrada o salida según la proyección.
