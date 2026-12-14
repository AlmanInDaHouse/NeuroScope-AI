# Referencias inspeccionadas

| Proyecto | Revisión | Licencia | Hallazgo |
|---|---|---|---|
| [TokenPrint](https://github.com/Sudharsanselvaraj/Token-Print) | ea179339a136299d077f99550de2e2a419df7fbf | MIT, Sudharsan Selvaraj | Inspección local del código. `backend/app/model.py` registra pre/post hooks, activa atención por compatibilidad y propaga `past_key_values`. `main.py` expone REST y `/ws/generate`. `inference/adapters/qwen.py` declara capacidades y `trace.py` almacena frames en una lista y serializa JSON versionado. `Scene.tsx` configura DPR y estadísticas de instancias y `TransformerStack.tsx` contiene nodos sin culling. Se revisaron el catálogo de tests, la validación de procedencia y la orquestación descrita en README. |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | aa539fde9b03003f26986b7f406ac59779066c60 | MIT | Hook points y ActivationCache son referencias para asignar nombres a las activaciones. La ejecución de referencia en NeuroScope usa módulos originales de Transformers. |
| [LLM Transparency Tool](https://github.com/facebookresearch/llm-transparency-tool) | f1340f0757b959c75c139f7aa91aef16eddced67 | CC BY-NC 4.0, ver LICENSE | Sus vistas vinculan tokens y componentes. La condición no comercial desaconseja incorporar código. |
| [Ecco](https://github.com/jalammar/ecco) | 2a38a1360c8edb2e4ff4a08fba404b5164c21e06 | BSD-3-Clause | Referencia para presentar activaciones y rankings en una interfaz interactiva de investigación. |
| [LLM Viz](https://github.com/bbycroft/llm-viz) | 9da93742382f1bf36c020c38a1ace454e82c4490 | MIT | Referencia de descomposición visual de operaciones matriciales. |
| [Netron](https://github.com/lutzroeder/netron) | 6fb3caafab7fff66f1a6f95329df3b84b52937e4 | MIT | El URL solicitado devolvió 404. Se verificó el repositorio alternativo, útil como referencia de navegación de grafos y formatos. |
| [NNsight](https://github.com/ndif-team/nnsight) | 362198085a8d51db4dec4766b0f76ceae3499170 | MIT | Referencia de trazado y edición de estados internos con alcance delimitado. |

La búsqueda inicial del workspace no encontró definiciones históricas de `d_basin`, `kappa_local` ni `cos_dir`. La métrica angular nueva sigue la ecuación explícita de la solicitud.
