# H0–H3 · Contrato de la primera entrega

- H0. Inventario Windows, revisión de referencias, decisión de arquitectura y entorno aislado.
- H1. Un modelo residente. La API devuelve módulos y parámetros reales, incluidos aliases. Un nombre estable permite consultar coordenadas, fragmentos y estadísticas acotadas.
- H2. Vista 3D bajo demanda con selección sincronizada entre árbol, escena, mapa matricial e inspector. Alternativa 2D accesible. Los puntos representan muestras con coordenadas explícitas.
- H3. Decodificación greedy en CPU FP32. Un avance invoca prefill; los siguientes reutilizan KV cache. Cada frame enlaza token, paso, capturas, salidas de bloque y metadatos. Stop es cooperativo y Pause controla la reproducción. Se conserva un registro incremental que puede abrirse sin el modelo activo.
- Aceptación. Cargar la revisión fijada de Qwen, comparar un peso y logits contra PyTorch, verificar la máscara causal y la eliminación de hooks. Navegar árbol y escena, generar tokens, pausar, retroceder y reproducir mediante navegador local.
