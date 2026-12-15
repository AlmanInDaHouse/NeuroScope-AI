import {useEffect, useState} from 'react';
import {Network, layouts, type Layout} from './Network';
import {api, concise, type Architecture} from './types';

type Top={text:string;id:number;p:number};
type Layer={gradient:number;delta:number;before:number;after:number;shift:number;trained:boolean};
type Step={step:number;loss:number;example:number;layers:Layer[];top:Top};
type Example={prompt:string;answer:string};
type Config={probe:string;steps:number;layers:number;rank:number;lr:number;seed:number;examples:Example[]};
type Job={id:string;model:string;revision:string|null;config:Config;trainable?:number;phase:string;status:string;
  frames:Step[];base?:Top;error?:string;created:number};
type History={current:Job;saved:string[]};
const initial='¿Cuál es la capital de Nébora?';
const metrics={shift:'Activación',delta:'Pesos',gradient:'Gradiente'};
const explanations={
  shift:'Distancia L2 (cuánto se ha movido la representación del último token de control respecto a la base).',
  delta:'Norma de ΔW (tamaño del ajuste acumulado en las matrices de consulta y valor).',
  gradient:'Norma del gradiente (intensidad de la señal de corrección de los factores LoRA antes de actualizar).'
};
const status:Record<string,string>={running:'Entrenando',completed:'Completado',cancelled:'Detenido',error:'Error'};
const fmt=(n:number)=>n===0?'0':n.toPrecision(4);
const token=(t:Top)=>JSON.stringify(t.text)+' · '+(100*t.p).toFixed(2)+' %';
function Weight({job,layer,step,arch}:{job:Job;layer:number;step:number;arch:Architecture}){
  const [proj,setProj]=useState('q_proj');
  const [r,setR]=useState(0);
  const [c,setC]=useState(0);
  const [result,setResult]=useState<{base:number;delta:number;effective:number}|null>(null);
  const [error,setError]=useState('');
  const shape=arch.tensors[arch.blocks[layer]+'.self_attn.'+proj+'.weight'].shape;
  useEffect(()=>{
    let live=true;
    setResult(null);setError('');
    const handle=window.setTimeout(()=>{
      api<{base:number;delta:number;effective:number}>(`/training/${job.id}/weight?step=${step}&layer=${layer}&projection=${proj}&row=${r}&col=${c}`)
        .then(v=>{if(live)setResult(v)}).catch(e=>{if(live)setError(e.message)});
    },180);
    return ()=>{live=false;clearTimeout(handle)};
  },[job.id,layer,step,proj,r,c]);
  return <details>
    <summary>Peso individual (base + ΔW)</summary>
    <div className="controls weight-coordinate">
      <select aria-label="Proyección adaptada" value={proj} onChange={e=>{setR(0);setProj(e.target.value)}}>
        <option value="q_proj">Q (consulta)</option><option value="v_proj">V (valor)</option>
      </select>
      <label>Fila<input type="number" min={0} max={shape[0]-1} value={r} onChange={e=>setR(+e.target.value)}/></label>
      <label>Columna<input type="number" min={0} max={shape[1]-1} value={c} onChange={e=>setC(+e.target.value)}/></label>
    </div>
    <small>{shape.join(' × ')} · Paso {step} · DERIVED</small>
    {error&&<p className="error">{error}</p>}
    {result&&<dl><dt>Base</dt><dd>{concise(result.base)}</dd><dt>ΔW</dt><dd>{concise(result.delta)}</dd>
      <dt>Efectivo</dt><dd data-testid="effective">{concise(result.effective)}</dd></dl>}
  </details>
}
function Loss({frames,index,pick}:{frames:Step[];index:number;pick:(i:number)=>void}){
  const max=Math.max(.001,...frames.map(f=>f.loss));
  const x=(i:number)=>10+610*i/Math.max(1,frames.length-1);
  const y=(n:number)=>100-90*n/max;
  return <div className="loss">
    <strong>Pérdida <span>(error al predecir la respuesta de entrenamiento)</span></strong>
    <svg viewBox="0 0 630 110" role="img" aria-label="Pérdida por paso">
      {[10,55,100].map(y=><path key={y} d={'M10 '+y+'H620'} stroke="#264253" strokeDasharray="4 5"/>)}
      <polyline stroke="#67e5d5" strokeWidth="2.5" points={frames.map((f,i)=>x(i)+','+y(f.loss)).join(' ')} fill="none"/>
      {frames.map((f,i)=><circle key={i} cx={x(i)} cy={y(f.loss)} r={index===i?6:3} fill={index===i?'#ffb568':'#6fe7d2'} onClick={()=>pick(i)}><title>Paso {i+1} · {f.loss}</title></circle>)}
    </svg>
    <div className="scale"><span>Inicio {fmt(frames[0].loss)}</span><b>Paso {index+1} · {fmt(frames[index].loss)}</b><span>Último {fmt(frames.at(-1)!.loss)}</span></div>
  </div>
}

export function Training({arch,openModels,onBusy}:{arch:Architecture|null;openModels:()=>void;onBusy:(busy:boolean)=>void}){
  const [data,setData]=useState(JSON.stringify({prompt:initial,answer:'Liria.'}));
  const [probe,setProbe]=useState(initial);
  const [steps,setSteps]=useState(24);
  const [layers,setLayers]=useState(Math.min(4,arch?.blocks.length??4));
  const [lr,setLr]=useState(.002);
  const [rank,setRank]=useState(4);
  const [history,setHistory]=useState<History>();
  const [past,setPast]=useState<Job|null>(null);
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState('');
  const [layout,setLayout]=useState<Layout>('Órbita');
  const [metric,setMetric]=useState<keyof typeof metrics>('shift');
  const [layer,setLayer]=useState<number|null>(null);
  const [selected,setSelected]=useState<number|null>(null);
  const [question,setQuestion]=useState(initial);
  const [comparison,setComparison]=useState<{base:string;tuned:string;step:number}|null>(null);
  const [refresh,setRefresh]=useState(0);
  const running=history?.current.status==='running';
  const job=past??(history?.current.id?history.current:undefined);
  const frames=job?.frames??[];
  const idx=selected===null?frames.length-1:Math.min(selected,frames.length-1);
  const f=frames[idx];
  const n=f?.layers.length??arch?.blocks.length??0;
  const selectedLayer=Math.min(layer??(n-1),n-1);
  const row=f?.layers[selectedLayer];
  const supported=arch&&['qwen2','llama'].includes(arch.family);
  useEffect(()=>{
    let live=true, timer:number;
    async function poll(){
      try{
        const h=await api<History>('/training');
        if(!live)return;
        setHistory(h);
        onBusy(h.current.status==='running');
        if(h.current.status==='running')timer=window.setTimeout(poll,450);
      }catch(e){if(live){setError(String(e));timer=window.setTimeout(poll,3000)}}
    }
    void poll();
    return ()=>{live=false;clearTimeout(timer)};
  },[refresh,onBusy]);
  useEffect(()=>{
    setSelected(null);setLayer(null);setComparison(null);
    if(job)setQuestion(job.config.probe);
  },[job?.id]);
  useEffect(()=>setComparison(null),[idx]);
  async function act(work:()=>Promise<void>){
    setBusy(true);setError('');
    try{await work()}catch(e){setError(e instanceof Error?e.message:String(e))}finally{setBusy(false)}
  }
  function start(){
    void act(async()=>{
      const examples=data.split(/\r?\n/).filter(s=>s.trim()).map((line,i)=>{
        try{
          const obj=JSON.parse(line);
          if(typeof obj.prompt!=='string'||typeof obj.answer!=='string')throw Error();
          return {prompt:obj.prompt,answer:obj.answer};
        }catch{throw Error('Revisa la línea '+(i+1)+'. Usa un objeto JSON con prompt y answer por línea.')}
      });
      if(!Number.isInteger(steps)||steps<1||steps>128||lr<=0||lr>.01)throw Error('Indica de 1 a 128 pasos enteros y una tasa mayor que 0 y como máximo 0,01.');
      if(!examples.length||examples.length>64)throw Error('Usa entre 1 y 64 ejemplos.');
      const config:Config={examples,probe,steps,layers,lr,rank,seed:42};
      if(new Blob([JSON.stringify(config)]).size>65536)throw Error('Reduce los ejemplos a menos de 64 KiB.');
      await api('/training','POST',config);
      setHistory(await api<History>('/training'));
      setPast(null);setRefresh(r=>r+1);
    })
  }
  const locked=busy||running;
  const disabled=locked||!supported||!history;
  const match=arch?.key===job?.model&&arch?.revision===job?.revision;
  return <section className="tune">
    <div className="tune-title"><div><h2>Ajuste fino con LoRA</h2>
      <p>LoRA (adaptación de bajo rango) entrena matrices pequeñas y conserva los pesos originales.</p></div>
      <div className="controls">
        {job&&<span className="badge derived">{status[job.status]} {job.phase}</span>}
        <select aria-label="Ajustes guardados" value={past?.id??''} disabled={locked} onChange={e=>{
          const id=e.target.value;
          if(!id)setPast(null);
          else void act(async()=>setPast(await api<Job>('/training/'+id)))
        }}><option value="">Último ajuste</option>{history?.saved.filter(k=>k!==history.current.id).map(k=><option key={k} value={k}>Ajuste {k.slice(0,8)}</option>)}</select>
      </div>
    </div>
    {(error||job?.error)&&<p role="alert" className="error readout">{error||job?.error}</p>}
    <div className="tune-grid">
      <aside className="panel setup">
        <h3>Preparar el ajuste</h3>
        {!supported&&<div><p>Carga Qwen2 o Llama para entrenar en CPU.</p><button onClick={openModels}>Ir a Modelos</button></div>}
        <label>Ejemplos JSONL <small>(una pregunta y su respuesta por línea)</small>
          <textarea aria-label="Ejemplos JSONL" spellCheck={false} rows={5} value={data} disabled={locked} onChange={e=>setData(e.target.value)}/></label>
        <label className="file">Abrir archivo local<input disabled={locked} type="file" accept=".jsonl,.txt" onChange={e=>{
          const file=e.target.files?.[0];if(file)void act(async()=>{
            if(file.size>65536)throw Error('El archivo supera 64 KiB.');
            setData(await file.text());
          })
        }}/></label>
        <label>Pregunta de control <small>(se evalúa después de cada paso)</small>
          <textarea rows={2} value={probe} disabled={locked} onChange={e=>setProbe(e.target.value)}/></label>
        <fieldset disabled={locked} className="params">
          <label>Pasos<input aria-label="Pasos" type="number" min={1} max={128} value={steps||''} onChange={e=>setSteps(+e.target.value)}/><small>(actualizaciones)</small></label>
          <label>Últimos bloques<select value={layers} onChange={e=>setLayers(+e.target.value)}>{Array.from({length:Math.min(8,arch?.blocks.length??8)},(_,i)=><option key={i}>{i+1}</option>)}</select><small>(dónde adaptar)</small></label>
          <label>Rango<select value={rank} onChange={e=>setRank(+e.target.value)}>{[1,2,4,8,16].map(k=><option key={k}>{k}</option>)}</select><small>(capacidad LoRA)</small></label>
          <label>Tasa de aprendizaje<input type="number" min=".00001" max=".01" step=".0001" value={lr||''} onChange={e=>setLr(+e.target.value)}/><small>(tamaño del paso)</small></label>
        </fieldset>
        {running?<button disabled={busy} onClick={()=>void act(async()=>{await api('/training/'+history!.current.id+'/stop','POST')})}>Detener ajuste</button>:
        <button className="primary" disabled={disabled||!probe.trim()||!steps||!lr} onClick={start}>Entrenar adaptador</button>}
        <small>De 1 a 64 ejemplos en orden cíclico. Límite de 128 tokens por ejemplo, incluida la plantilla. Se guardan con las métricas en data/training. Nébora y Liria son ficticias.</small>
      </aside>
      <div className="panel display">
        <div className="chart-title"><h3>Red por bloques</h3><div className="segmented">{layouts.map(m=><button key={m} className={layout===m?'active':''} onClick={()=>setLayout(m)}>{m}</button>)}</div></div>
        <div className="chart-title"><div className="segmented">{(Object.keys(metrics) as (keyof typeof metrics)[]).map(k=>
          <button key={k} className={metric===k?'active':''} onClick={()=>setMetric(k)}>{metrics[k]}</button>)}</div>
          <span className={'badge '+(f?'derived':'conceptual')}>{f?'DERIVED':'CONCEPTUAL'}</span></div>
        {n>0?<Network layout={layout} values={f?.layers.map(x=>x[metric])??Array(n).fill(null)}
          active={n-(job?.config.layers??layers)} selected={selectedLayer} pick={setLayer}
          label={metrics[metric]} history={frames.map(x=>x.layers.map(l=>l[metric]))} cursor={idx} move={setSelected}/>:
          <div className="empty">Carga un modelo para ver su arquitectura.</div>}
        <p>{explanations[metric]} Cada columna o sector representa un bloque completo.</p>
        {job&&<div className="scrub"><b>Paso {idx+1} / {job.config.steps}</b>
          <input type="range" min={1} max={frames.length||1} value={idx+1||1} disabled={!frames.length} aria-label="Paso de entrenamiento" onChange={e=>setSelected(+e.target.value-1)}/>
          <button onClick={()=>setSelected(null)}>Último</button></div>}
        {f&&<Loss frames={frames} index={idx} pick={setSelected}/>}
        {!job&&<div className="tune-note">Elige un bloque para inspeccionarlo. Al entrenar verás la pérdida antes de cada actualización y los cambios medidos después.</div>}
      </div>
      <aside className="panel findings">
        <h3>{n?'Bloque '+selectedLayer:'Inspector'}</h3>
        {row?<><p>{row.trained?'Q y V con LoRA (consulta y valor de la atención)':'Bloque congelado (sin actualización)'}</p>
          <dl><dt>Gradiente</dt><dd>{fmt(row.gradient)}</dd><dt>ΔW (ajuste)</dt><dd>{fmt(row.delta)}</dd>
          <dt>L2 inicial</dt><dd>{fmt(row.before)}</dd><dt>L2 ajustada</dt><dd>{fmt(row.after)}</dd>
          <dt>Desplazamiento</dt><dd>{fmt(row.shift)}</dd></dl></>:<p>La base se mantiene fija. Los últimos bloques elegidos reciben adaptadores en Q (qué buscar) y V (qué información transmitir).</p>}
        {job?.status==='completed'&&arch&&match&&row?.trained&&<Weight job={job} layer={selectedLayer} step={idx+1} arch={arch}/>}
        <h3>Primer token</h3>
        <p>{job?.config.probe??probe}</p>
        {job?.base&&<div className="top-token">Antes <b>{token(job.base)}</b></div>}
        {f&&<div className="top-token hot">Paso {f.step} <b>{token(f.top)}</b></div>}
        <small>Token (fragmento de texto). Se muestra el más probable al empezar la respuesta.</small>
        {job&&<><details><summary>Registro del ajuste</summary>
          <p>{job.model} · {job.trainable?.toLocaleString('es-ES')} parámetros entrenables</p>
          <p>{job.config.layers} bloques · rango {job.config.rank} · tasa {job.config.lr} · semilla {job.config.seed}</p>
          <p>Ejemplo {f?.example??'—'} de {job.config.examples.length}</p>
          {f&&<p>{job.config.examples[f.example-1].prompt} → {job.config.examples[f.example-1].answer}</p>}</details>
          {job.status==='completed'&&<small>Adaptador e instantáneas guardados en data/training.</small>}</>}
        <h3>Comparar respuestas</h3>
        <textarea rows={2} aria-label="Pregunta de comparación" value={question} onChange={e=>{setQuestion(e.target.value);setComparison(null)}} disabled={busy}/>
        <button disabled={locked||!match||job?.status!=='completed'||!question.trim()} onClick={()=>void act(async()=>{
          const pair=await api<{base:string;tuned:string}>('/training/'+job!.id+'/compare','POST',{prompt:question,step:idx+1});
          setComparison({...pair,step:idx+1})
        })}>{busy?'Procesando…':'Comparar con la base'}</button>
        {!match&&job&&<p>Carga la misma base que en el registro.</p>}
        {comparison&&comparison.step===idx+1&&<div className="answer-pair"><b>Base</b><p>{comparison.base||'Fin de secuencia'}</p><b>Con LoRA · paso {comparison.step}</b><p>{comparison.tuned||'Fin de secuencia'}</p></div>}
        <small>Usa el adaptador del paso seleccionado. Generación de hasta 24 tokens. Prueba otra pregunta para explorar si generaliza.</small>
      </aside>
    </div>
  </section>
}
