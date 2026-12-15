# Ajuste supervisado e inspección por paso

## Reproducción

Carga Qwen2.5-0.5B-Instruct en **Modelos** y abre **Entrenar**. Con el ejemplo ficticio incluido, usa 24 pasos, los últimos 4 bloques, rango 4 y tasa 0,002. Usa la pregunta del ejemplo como control inicial.

```json
{"prompt":"¿Cuál es la capital de Nébora?","answer":"Liria."}
```

1. Pulsa **Entrenar adaptador**. La base permanece congelada. El motor queda reservado hasta terminar o detener el trabajo.
2. En **Circuito**, compara un bloque congelado y otro adaptado. **Órbita** representa cada bloque mediante un sector. **Historial** organiza los pasos en filas y los bloques en columnas. Elige una celda para recuperar ambos. La escala de intensidad se recalcula por vista y métrica. Consulta los números al comparar pasos.
3. En **Pesos**, selecciona el bloque 23 y abre **Peso individual** tras finalizar. Prueba la fila 0 y la columna 0 de Q. Mueve el deslizador para consultar el cambio acumulado en cada paso.
4. En **Comparar respuestas**, genera una continuación del mismo prompt con la base y con el adaptador del paso seleccionado. La decodificación es voraz (elige el token más probable) y tiene un máximo de 24 tokens. Después cambia la pregunta a «¿Cómo se llama la capital de Nébora?». Para investigar generalización, reserva preguntas y respuestas que no se usen en el ajuste ni para elegir hiperparámetros.
5. **Mapas** usa las mismas tres representaciones para inferencia. Carga una traza del modelo activo o ejecuta una pregunta. El dato mostrado es la norma del residual del último token de cada paso de generación.

## Interpretación de los datos

- El entrenamiento utiliza pares de pregunta y respuesta en orden cíclico. Una fila por actualización. El tokenizer aplica la plantilla de chat al prefijo cuando está disponible. Se predice únicamente la respuesta y el token final EOS cuando está definido. Los índices de los objetivos se desplazan un token. La pérdida se calcula antes de actualizar y puede corresponder a un ejemplo diferente en cada paso.
- La base sigue en modo de evaluación con gradientes desactivados para sus parámetros. Se entrena con autograd sobre dos factores FP32 por proyección Q y V. A se inicializa con ruido normal escalado por la dimensión de entrada y B a cero. La semilla es 42 por defecto. Se usa AdamW sin decaimiento de peso y escala LoRA igual a uno (alfa igual al rango).
- El valor efectivo se deriva de W + B·A. Los hooks añaden la contribución al forward y se eliminan al terminar. El inspector general y las inferencias ordinarias siguen usando la base. Los adaptadores usan claves propias de NeuroScope en Safetensors.
- **Gradiente** mide la norma L2 conjunta de los gradientes de A y B de ambas proyecciones antes de actualizar. **Pesos** mide la norma de Frobenius conjunta de B·A después de actualizar. **Activación** mide la distancia L2 al residual original para la última posición del mismo prompt de control, antes de la normalización final. Las tres magnitudes son DERIVED. La ubicación de los nodos es conceptual. Los puntos de una columna representan un único bloque, sin correspondencia individual con neuronas.
- Se aceptan hasta 64 ejemplos y 128 pasos por trabajo, 128 tokens por ejemplo completo, rango máximo 16 y hasta 8 bloques finales. La API limita la solicitud a 64 KiB. Las instantáneas de cada trabajo se limitan a un presupuesto estimado de 256 MiB. No hay limpieza automática de trabajos completados.
- Los textos y las métricas se guardan en claro en `data/training/<id>/run.json`. Cada paso intermedio tiene un archivo `step-N.safetensors` y el último queda en `adapter.safetensors`. Detener conserva las métricas ya calculadas y descarta los adaptadores. La comparación verifica la clave y la revisión de la base. Si usas un modelo local sin revisión, conserva sus archivos sin cambios. No subas esta carpeta a Git.

## Evidencia del 15 de diciembre de 2026

Entorno Linux, PyTorch 2.8.0 CPU FP32, Transformers 4.57.6, Python 3.12 y Qwen2.5-0.5B-Instruct en la revisión `7ae557604adf67be50417f59c2c2f167def9a775`. Se verificó el SHA-256 de los pesos contra la validación local anterior.

| Comprobación | Resultado |
|---|---|
| Parámetros entrenables | 45 056 frente a 494 032 768 de la base |
| Pérdida supervisada del primer paso | 5,02709 |
| Pérdida supervisada del paso 24 | 0,02242 |
| Respuesta base | Comienza por «La capital de Nébora es la ciudad de Jhansi.» |
| Respuesta ajustada al terminar | «Liria.» |
| Retirada de LoRA | Se recuperó la misma continuación de la base en la prueba directa |
| Bloque 23 al final | Desplazamiento L2 de 64,175 y norma conjunta de ΔW de 2,5872 |
| Backend | 18 pruebas aprobadas, incluidas las dos del checkpoint real |
| Frontend | TypeScript y compilación Vite correctos. Aviso de tamaño del paquete Three.js |
| Navegador | Tres recorridos Playwright aprobados en Chromium con SwiftShader mediante configuración local para Linux. Incluyen coordenadas, pasos, comparación, recarga, inferencia y errores |
| Windows y NPU | La ejecución en Windows se detalla abajo. NPU pendiente |

Este resultado muestra la memorización de una asociación ficticia repetida. La disminución de pérdida en un ejemplo carece de valor como estimación de rendimiento en preguntas independientes. El ajuste con Llama queda pendiente de prueba con un checkpoint real. La validación no cubre una auditoría H9 completa.

## Comprobación en Windows del 15 de diciembre de 2026

Windows 11 Pro, AMD Ryzen AI 5 330, Python 3.11.9, PyTorch 2.8.0+cpu con cuatro hilos y Transformers 4.57.6. Se usó el checkpoint local de Qwen en la revisión indicada arriba, con carga CPU FP32.

| Comprobación | Resultado |
|---|---|
| Backend | 18 pruebas aprobadas. Incluyen dos casos con Qwen preentrenado y comprobaciones de pérdida, deltas LoRA y restauración exacta de pesos con una fixture |
| Frontend | TypeScript y Vite correctos. Vite avisó del tamaño del paquete Three.js |
| Navegador | Tres recorridos Playwright aprobados en Chrome. El laboratorio entrenó con Qwen real, inspeccionó dos instantáneas y comprobó las vistas, la comparación y la recarga |
| Ajuste real | 3 pasos, 4 bloques, rango 4, tasa 0,002 y semilla 42. Se entrenaron 45 056 parámetros. Pérdidas de 5,02709, 4,80073 y 4,45645 |
| Métricas derivadas y persistencia | En el bloque 23, norma conjunta de ΔW de 0,38070 y desplazamiento L2 del residual de 3,66802. Se generaron dos instantáneas intermedias y el adaptador final en Safetensors |
| Duración observada | 2,54 s desde la creación del trabajo hasta la escritura del informe, para esos tres pasos y con Qwen ya cargado |
| Arranque local | `start.ps1 -Open` abrió NeuroScope en Chrome. La página y la API de entrenamiento respondieron con HTTP 200 en el puerto 8765 |

Se ejecutó `powershell.exe -NoProfile -ExecutionPolicy Bypass -File test.ps1 -Real -Browser`. Esta comprobación de Windows cubre tres pasos del ejemplo ficticio. El piloto completo de 24 pasos corresponde a la ejecución en Linux.

La repetición de `test.ps1 -Real -Browser` antes de publicar la rama confirmó 16 pruebas de backend sin checkpoint preentrenado, dos con Qwen preentrenado y tres recorridos Playwright en Chrome. La compilación terminó correctamente con el aviso de Vite sobre el tamaño del paquete de Three.js.
