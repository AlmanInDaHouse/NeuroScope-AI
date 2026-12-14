# Inventario AMD

Windows 11 Pro 10.0.26200. Ryzen AI 5 330, 4 núcleos y 8 hilos. Memoria visible 31.12 GiB. El inventario inicial reportó 16.52 GiB libres y unos 763 GiB de disco. Radeon 820M con driver 32.0.13062.11. Windows enumera la NPU como `NPU Compute Accelerator Device`, estado OK y driver 32.0.203.240.

El runtime local es PyTorch 2.8.0+cpu con Transformers 4.57.6. CUDA no está disponible. El entorno no contiene `onnxruntime`, `onnxruntime_genai` ni `torch_directml`. Ningún driver ni configuración global se modificó.

La documentación de AMD describe ONNX Runtime GenAI para NPU e híbrido NPU+iGPU en Ryzen AI 300 compatibles. Para Windows ML, la guía exige driver NPU 32.0.203.280 o posterior en la configuración documentada, superior al instalado. VitisAI EP, DirectML y los grafos exportados tienen contratos de observabilidad distintos a los hooks PyTorch. El soporte operativo del checkpoint y de las salidas intermedias requiere evaluación específica. [AMD Ryzen AI LLM Overview](https://ryzenai.docs.amd.com/en/latest/llm/overview.html) · [Instalación AMD Windows ML](https://ryzenai.docs.amd.com/projects/WinML/en/latest/installation.html)

La prueba WebGL2 identifica ANGLE sobre Radeon 820M mediante Direct3D 11. La detección de la interfaz WebGPU se realiza en el navegador. El render y los benchmarks comparativos WebGPU, DirectML, ONNX Runtime GenAI y NPU están pendientes.
