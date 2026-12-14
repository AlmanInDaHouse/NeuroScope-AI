# Benchmark local de Qwen 2.5 0.5B Instruct

Equipo Windows 11 Pro 10.0.26200, Ryzen AI 5 330, cuatro hilos de PyTorch y PyTorch 2.8.0+cpu FP32. Revisión `7ae557604adf67be50417f59c2c2f167def9a775`. Tres ejecuciones secuenciales de un prompt en español, 38 tokens de entrada incluida la plantilla, batch 1, límite de 12 tokens nuevos y parada EOS tras 8 tokens generados.

| Perfil | Prefill medido hasta el frame | Mediana de decode por frame | Tokens/s extremo a extremo | Traza |
|---|---:|---:|---:|---:|
| LIGHT | 310.58 ms | 148.45 ms | 5.72 | 4.71 MiB |
| STANDARD | 343.88 ms | 159.56 ms | 5.32 | 9.01 MiB |
| RESEARCH | 334.95 ms | 160.27 ms | 5.21 | 13.49 MiB |

Carga 1.69 s. Pico RSS del proceso 3 285 213 184 bytes, aproximadamente 3.06 GiB, muestreado cada 25 ms. La latencia registrada incluye el forward, hooks y preparación de metadatos. Tokens/s incluye asimismo la persistencia. Las tres ejecuciones devuelven «La capital de España es Madrid.». La prueba se ejecutó en paralelo a una suite local, de modo que estas mediciones son descriptivas y corresponden a esa carga del equipo. No se usa warm-up descartado. El JSON local se conserva en `data/benchmark-local.json`.

## WebGL2

Playwright en Chrome, viewport 1440 × 1000. El renderer fue `ANGLE (AMD, AMD Radeon(TM) 820M Graphics (0x00001902) Direct3D11 vs_5_0 ps_5_0, D3D11)`. Se registraron **60 FPS** durante un arrastre de la vista global y **60 FPS** en una prueba independiente con 4096 puntos de la matriz Q de la primera capa. El objetivo inicial de 30 FPS se verificó en esas maniobras. Quedan pendientes las mediciones prolongadas y las comparativas WebGPU/NPU.

## Sesión RESEARCH en el límite inicial

Se ejecutó un prompt repetitivo controlado con exactamente 256 tokens de entrada, plantilla incluida, y se generaron 32 tokens. El pico de working set de Windows fue **3.13 GiB**, el tiempo hasta el primer frame fue **1.46 s**, la sesión tardó **7.15 s** y la traza ocupó **79.58 MiB**. La prueba coincidió parcialmente con la suite de navegador. El reporte bruto está en `data/benchmark-stress.json`.
