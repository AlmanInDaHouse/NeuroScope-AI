# ADR 001 · Runtime científico local

**Decisión.** Arquitectura propia con FastAPI, Transformers, PyTorch CPU FP32 y React Three Fiber. Reutiliza las bibliotecas de ejecución y renderizado de referencia como dependencias. Los repositorios estudiados sirven como referencias de diseño.

| Opción | Evaluación |
|---|---|
| Extender TokenPrint | Acelera la cobertura visual y dispone de tests. Su runtime reúne WebGPU, GGUF, despliegue público y depuración, con Next.js y resolución de capacidades distribuida. La vertical local necesita un contrato más pequeño y una ruta de ejecución con instrumentación verificable. |
| Extraer módulos de TokenPrint | Los módulos de hooks, escena y adaptadores dependen de sus contratos internos. El grabador acumula frames en memoria y su formato JSON no cubre los vectores binarios requeridos. El coste de adaptar esos límites se acerca al de implementar los contratos pequeños localmente. |
| Aplicación propia | Permite bloquear la residencia a un modelo, definir formatos acotados, comparar con la ejecución oficial y servir el cliente desde el mismo origen. Implica implementar y validar las interacciones del laboratorio. |

El diseño toma como referencia los puntos de observación de TokenPrint y las vistas por nivel de detalle. No se incorpora código ni recursos de los repositorios evaluados. Las versiones de las dependencias se registran en los manifiestos y el lock de npm.
