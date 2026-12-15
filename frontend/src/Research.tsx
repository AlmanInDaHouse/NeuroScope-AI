import {useEffect, useState} from 'react';
import {Canvas} from '@react-three/fiber';
import {Line, OrbitControls} from '@react-three/drei';
import {Heatmap} from './Scene';
import {api, concise} from './types';
import type {Architecture, Distribution, Frame, Grid, Meta} from './types';

type Action = (work: () => Promise<unknown>) => void;
const unavailable = <div className="empty small"><span className="badge unavailable">UNAVAILABLE</span><p>Se necesita un modelo activo o una traza compatible.</p></div>;
const derived = <span className="badge derived">DERIVED</span>;

type ActivationReport = {sample:Grid;position:number;shape:number[];
  positive:{index:number;value:number}[];negative:{index:number;value:number}[];
  statistics:{l2:number;mean:number;std:number;near_zero:number;histogram:{counts:number[]}}};

export function Activations({meta,frame,action}: {meta:Meta|null;frame?:Frame;action:Action}) {
  const [name,setName] = useState('');
  const [position,setPosition] = useState(-1);
  const [result,setResult] = useState<ActivationReport|null>(null);
  const [coordinate,setCoordinate] = useState('');
  useEffect(() => {setResult(null);setCoordinate('');}, [meta?.id,frame?.step,name,position]);
  if (!meta || !frame) return unavailable;
  const options = frame.events.filter(e=>e.stored && e.shape.length===3);
  const chosen = options.find(e=>e.name===name) ?? options.find(e=>e.name.endsWith('.activación_mlp')) ?? options[0];
  const layers = frame.events.filter(e=>e.name.endsWith('.residual'));
  const scale = Math.max(1,...layers.map(e=>Number(e.l2)));
  return <div className="content stack">{derived}<p>Norma L2 (tamaño del vector) del residual del último token de este paso. Las neuronas MLP necesitan una captura RESEARCH.</p>
    <div className="hist" aria-label="Normas residuales por capa">{layers.map(e => <i key={e.name}
      style={{height:`${100*Number(e.l2)/scale}%`}} title={`${e.name} · ${concise(e.l2)}`}/>)}</div>
    <small>Escala de norma L2 · 0–{concise(scale)}</small>
    <div className="controls"><label>Captura <select aria-label="Captura de activación" value={chosen?.name ?? ''} onChange={e=>setName(e.target.value)}>
      {options.map(e=><option key={e.name}>{e.name}</option>)}</select></label>
      <label>Posición local <input type="number" min={-1} max={frame.positions.length-1} value={position} onChange={e=>setPosition(Number(e.target.value))}/></label>
      <button disabled={!chosen} onClick={()=>action(async()=>setResult(await api(
        `/traces/${meta.id}/${frame.step}/activation?name=${encodeURIComponent(chosen.name)}&position=${position}`)))}>Analizar activaciones</button></div>
    {result && <>
      <small>Shape {result.shape.join(' × ')} · posición local {result.position} · norma {concise(result.statistics.l2)} · media {concise(result.statistics.mean)} · σ {concise(result.statistics.std)}</small>
      <Heatmap matrix={result.sample} onCell={(_,i,v)=>setCoordinate(`Dimensión ${i} · ${v}`)}/>
      {coordinate && <output className="readout">{coordinate}</output>}
      <table><thead><tr><th>Índice positivo</th><th>Activación</th><th>Índice negativo</th><th>Activación</th></tr></thead>
        <tbody>{Array.from({length:Math.max(result.positive.length,result.negative.length)},(_,i)=><tr key={i}>
          {[result.positive[i],result.negative[i]].map((row,side)=><Pair key={side} index={row?.index} value={row?.value}/>)}
        </tr>)}</tbody></table>
      <div className="hist" aria-label="Histograma de activaciones">{result.statistics.histogram.counts.map((n,i,arr)=>
        <i key={i} style={{height:`${100*n/Math.max(1,...arr)}%`}} title={String(n)}/>)}</div>
    </>}
  </div>;
}

function Pair({index,value}: {index?:number;value?:number}) {
  return <><td>{index ?? '—'}</td><td>{value===undefined?'—':concise(value)}</td></>;
}

function Table({distribution}: {distribution: Distribution}) {
  return <div><small>Entropía {concise(distribution.entropy)} nats · margen {concise(distribution.margin)}</small>
    <table><thead><tr><th>Token</th><th>ID</th><th>Logit</th><th>Probabilidad</th></tr></thead><tbody>
      {distribution.top.map(t => <tr key={t.id}><td><code>{JSON.stringify(t.text)}</code></td><td>{t.id}</td>
        <td>{concise(t.logit)}</td><td>{(t.p * 100).toFixed(3)} %</td></tr>)}</tbody></table>
    {distribution.selected && <small>ID {distribution.selected.id} · ranking {distribution.selected.rank} ·
      p {concise(distribution.selected.p)} · logit {concise(distribution.selected.logit)}</small>}</div>;
}

export function Attention({meta, frame, action}: {meta: Meta|null;frame?:Frame;action:Action}) {
  const [head,setHead] = useState(0);
  const [compare,setCompare] = useState(1);
  const [data,setData] = useState<Grid|null>(null);
  const [other,setOther] = useState<Grid|null>(null);
  const [coordinate,setCoordinate] = useState('');
  const [component,setComponent] = useState('attention');
  const [query,setQuery] = useState(-1);
  const [summary,setSummary] = useState<{query:number;entropy:number;head:number;sum:number;
    future_keys:number[];connections:{position:number;weight:number}[]}|null>(null);
  useEffect(() => {setData(null);setOther(null);setCoordinate('');setSummary(null);setQuery(-1);}, [meta?.id,frame?.step,component]);
  if (!meta || !frame) return unavailable;
  const layer = meta.request.layer;
  const name = `L${layer}.${component}`;
  const historyCache = component.endsWith('_cache_history');
  const storedName = historyCache ? name.replace('_history','_new') : name;
  const exists = frame.events.some(e => e.name === storedName && e.stored);
  const matrix = component === 'attention';
  const grouped = component.includes('_cache_');
  const headCount = grouped ? meta.kv_heads : meta.heads;
  const perHead = matrix || grouped || component === 'q_rotary';
  const fetchHead = (n: number) => api<{sample:Grid}>(`/traces/${meta.id}/${frame.step}/tensor?name=${encodeURIComponent(name)}&head=${n}`);
  const selectCell = (r: number,c: number,v: string|number) => setCoordinate(matrix ?
    `Query ${frame.positions[r]} · Key ${c} · valor ${v} · ${c > frame.positions[r] ? 'enmascarado causalmente' : 'visible por causalidad'}` :
    `Posición ${historyCache ? r : frame.positions[r]} · dimensión ${c} · valor ${v}`);
  return <div className="content stack">
    <span className="badge real">REAL</span><p>Capa {layer} · {meta.heads} cabezas Q · {meta.kv_heads} KV · {frame.phase}.
      Las filas corresponden a queries (qué se busca) y las columnas a keys (con qué se compara). La atención describe una distribución, por lo que la causalidad exige una intervención.</p>
    <div className="controls"><select aria-label="Componente de atención" value={component} onChange={e => setComponent(e.target.value)}>
      {['attention','q_proj','k_proj','v_proj','q_rotary','k_cache_new','v_cache_new','k_cache_history','v_cache_history','c_attn']
        .map(n => <option key={n}>{n}</option>)}</select>
      {perHead && <label>Cabeza <input type="number" min={0} max={headCount-1} value={Math.min(head,headCount-1)} onChange={e=>setHead(Number(e.target.value))}/></label>}
      <button disabled={!exists} onClick={() => action(async () => setData((await fetchHead(Math.min(head,headCount-1))).sample))}>Consultar captura</button>
      {matrix && <><label>Comparar <input type="number" min={0} max={meta.heads-1} value={compare} onChange={e=>setCompare(Number(e.target.value))}/></label>
        <button disabled={!exists} onClick={() => action(async () => setOther((await fetchHead(compare)).sample))}>Ver segunda cabeza</button></>}
    </div>
    {!exists && <p><span className="badge unavailable">UNAVAILABLE</span> Ejecuta con STANDARD para atención o RESEARCH para proyecciones.</p>}
    {data && <><span className={`badge ${data.provenance?.toLowerCase() ?? 'real'}`}>{data.provenance ?? 'REAL'}</span>
      <Heatmap matrix={data} onCell={selectCell}/><small>{data.represented}/{data.total} · {data.method}</small></>}
    {other && <Heatmap matrix={other} onCell={selectCell}/>}
    {coordinate && <output className="readout">{coordinate}</output>}
    {matrix && exists && <div className="controls"><label>Query local <input type="number" min={-1}
      max={frame.positions.length-1} value={query} onChange={e=>setQuery(Number(e.target.value))}/></label>
      <button onClick={()=>action(async()=>setSummary(await api(`/traces/${meta.id}/${frame.step}/attention?head=${head}&query=${query}`)))}>Explorar conexiones</button></div>}
    {summary && <div className="readout stack">{derived}<small>Posición Q {summary.query} · cabeza {summary.head} · entropía {concise(summary.entropy)} nats · suma {concise(summary.sum)}</small>
      <small>{summary.future_keys.length} keys posteriores, excluidas por causalidad</small>
      <table><thead><tr><th>Conexiones principales</th><th>Peso</th></tr></thead><tbody>
        {summary.connections.map(edge=><tr key={edge.position}><td>Q {summary.query} → K {edge.position}</td>
          <td><meter min={0} max={1} value={edge.weight}/> {concise(edge.weight)}</td></tr>)}</tbody></table>
    </div>}
    {matrix && <small>{derived} Máscara causal por posiciones absolutas. Las columnas con key posterior a query se excluyen.</small>}
  </div>;
}

export function Lens({meta,frame,action}: {meta:Meta|null;frame?:Frame;action:Action}) {
  const [token,setToken] = useState('');
  const [position,setPosition] = useState(-1);
  const [lens,setLens] = useState<{layers:(Distribution & {name:string})[];final:Distribution;reference_position:number;selected_position:number}|null>(null);
  useEffect(() => {setLens(null);}, [meta?.id,frame?.step]);
  if (!meta || !frame) return unavailable;
  return <div className="content stack">{derived}<p>Logit Lens (estima qué token destacaría al leer cada capa con la salida final). Es una proyección interpretativa.
    Selecciona una posición local al forward. Los logits finales guardados corresponden a la última posición de ese paso.</p>
    <div className="controls"><label>Posición <input type="number" min={-1} value={position} onChange={e=>setPosition(Number(e.target.value))}/></label>
      <label>ID a seguir <input type="number" min={0} value={token} onChange={e=>setToken(e.target.value)}/></label>
      <button onClick={() => action(async () => setLens(await api(`/traces/${meta.id}/${frame.step}/lens?position=${position}${token ? '&token='+token : ''}`)))}>Proyectar</button></div>
    {lens && <div className="stack"><details open><summary>Predicción final · posición {lens.reference_position}</summary><Table distribution={lens.final}/></details>
      <small>Proyecciones · posición {lens.selected_position}</small>
      {lens.layers.map(layer => <details key={layer.name}><summary>{layer.name} · {layer.top[0]?.text} · H {concise(layer.entropy)}
        {layer.selected ? ` · ranking ${layer.selected.rank}` : ''}</summary><Table distribution={layer}/></details>)}</div>}
  </div>;
}

type InterventionResult = {id:string;restored: boolean;restoration_max_abs:number;kl_baseline_experimental:number;
  baseline:Distribution;experimental:Distribution;delta:{id:number;text:string;logit:number;p:number}[];
  activation:{before:unknown;after:unknown}};

export function Lab({arch,selection,action}: {arch:Architecture|null;selection:{layer:number;tensor:string};action:Action}) {
  const [prompt,setPrompt] = useState('¿Cuál es la capital de España?');
  const [source,setSource] = useState('¿Cuál es la capital de Francia?');
  const [kind,setKind] = useState('neuron');
  const [index,setIndex] = useState(0);
  const [value,setValue] = useState(0);
  const [position,setPosition] = useState(-1);
  const [sourcePosition,setSourcePosition] = useState(-1);
  const [coordinates,setCoordinates] = useState('0,0');
  const [result,setResult] = useState<InterventionResult|null>(null);
  const [busy,setBusy] = useState(false);
  const [history,setHistory] = useState<{id:string;prompt:string;kind:string;time:string;has_arrays:boolean}[]>([]);
  const refresh = async()=>setHistory(await api('/interventions'));
  useEffect(()=>{action(async()=>setHistory(await api('/interventions')));},[action]);
  const records = <details><summary>Historial de intervenciones ({history.length})</summary>
    {history.map(item=><div className="record" key={item.id}><div>
      <b>{item.kind} · {item.prompt}</b><small>{new Date(item.time).toLocaleString('es-ES')}</small></div>
      <div className="controls"><button onClick={()=>action(async()=>setResult(await api('/interventions/'+item.id)))}>Ver resultado</button>
        {item.has_arrays && <a className="button" href={'/api/interventions/'+item.id+'/export'}>Deltas NPZ</a>}</div></div>)}</details>;
  if (!arch) return unavailable;
  return <div className="content stack">{derived}<p>Compara los logits (puntuaciones previas a la probabilidad) del siguiente token con y sin una intervención.
    Capa seleccionada <b>{selection.layer}</b>. La posición −1 selecciona el último token del prefijo.</p>
    <label>Prompt base <input value={prompt} onChange={e=>setPrompt(e.target.value)}/></label>
    <div className="controls"><label>Intervención <select value={kind} onChange={e=>setKind(e.target.value)}>
      <option value="neuron">Ablación MLP (anula una neurona)</option><option value="head">Ablación de cabeza (anula su aporte)</option>
      <option value="scale">Escalar neurona</option><option value="replace">Sustituir valor</option>
      <option value="patch">Patching (trasplanta una salida MLP)</option><option value="weight">Editar peso temporal</option>
    </select></label>
      {!['patch','weight'].includes(kind) && <label>Índice <input type="number" min={0} value={index} onChange={e=>setIndex(Number(e.target.value))}/></label>}
      {kind!=='weight' && <label>Posición <input type="number" min={-1} value={position} onChange={e=>setPosition(Number(e.target.value))}/></label>}
      {['scale','replace','weight'].includes(kind) && <label>Valor <input type="number" step="any" value={value} onChange={e=>setValue(Number(e.target.value))}/></label>}
    </div>
    {kind==='weight' && <div className="controls"><code>{selection.tensor || 'Selecciona un tensor'}</code>
      <label>Coordenadas <input value={coordinates} onChange={e=>setCoordinates(e.target.value)}/></label></div>}
    {kind==='patch' && <div className="controls"><label>Prompt donante <input value={source} onChange={e=>setSource(e.target.value)}/></label>
      <label>Posición donante <input type="number" min={-1} value={sourcePosition} onChange={e=>setSourcePosition(Number(e.target.value))}/></label></div>}
    <button className="primary" disabled={busy || (kind==='weight' && !selection.tensor)} onClick={() => action(async () => {
      setBusy(true);try {setResult(await api('/interventions','POST',{prompt,source,kind,index,position,value,layer:selection.layer,
        tensor:selection.tensor,source_position:sourcePosition,coordinates: kind==='weight' ? coordinates.split(',').map(Number) : []})); await refresh();}
      finally {setBusy(false);}
    })}>{busy ? 'Ejecutando…' : 'Comparar intervención'}</button>
    {records}
    {result && <><div className="readout">Restauración {result.restored ? 'verificada' : 'fallida'} · error máximo {concise(result.restoration_max_abs)} ·
      KL {concise(result.kl_baseline_experimental)}</div><details><summary>Baseline</summary><Table distribution={result.baseline}/></details>
      <details><summary>Intervención</summary><Table distribution={result.experimental}/></details>
      <details><summary>Valores antes y después</summary><pre>{JSON.stringify(result.activation,null,2)}</pre></details>
      <table><thead><tr><th>Token</th><th>Δ logits</th><th>Δ p</th></tr></thead><tbody>{result.delta.map(t =>
        <tr key={t.id}><td>{JSON.stringify(t.text)} · {t.id}</td><td>{concise(t.logit)}</td><td>{concise(t.p)}</td></tr>)}</tbody></table></>}
  </div>;
}

type Metric = {l2:number;cumulative_length:number;step_norm:number|null;cos_dir:number|null;turn_angle_rad:number|null;
  turn_per_mean_step:number|null;projection_entropy:number};
type TrajectoryResult = {coordinates:[number,number,number][][];explained_variance:number[];
  series:{prompt:string;metrics:Metric[];span:number[];tokens:string[];ids:number[]}[];
  pairs:{pair:number[];layers:{euclidean:number;cosine_similarity:number|null;cosine_distance:number|null}[]}[]};

const plotColors = ['#52dfff','#b898ff','#53d59a','#ffda7f','#ff9ed7'];
export function Trajectories({arch,action}: {arch:Architecture|null;action:Action}) {
  const [prompts,setPrompts] = useState([
    {prompt:'Para financiar el piso, acudí al banco.',position:-1,start:''},
    {prompt:'Tras pasear por el parque, me senté en el banco.',position:-1,start:''},
  ]);
  const [result,setResult] = useState<TrajectoryResult|null>(null);
  const [flat,setFlat] = useState(false);
  const [busy,setBusy] = useState(false);
  if (!arch) return unavailable;
  const update = (index:number, change: Partial<typeof prompts[number]>) =>
    setPrompts(prompts.map((p,i) => i===index ? {...p,...change} : p));
  const fmt = (v:number|null) => v===null ? '∅' : concise(v);
  return <div className="content stack">{derived}<p>LTDM (compara cómo cambia la representación interna de dos o más textos). Alinea posiciones incluyendo la plantilla.
    −1 usa la última posición. Para alinear una palabra contextual, elige el último token de su span con el contexto relevante en el prefijo.</p>
    {prompts.map((p,i) => <div className="controls dataset-row" key={i}>
      <input aria-label={`Prompt ${i+1}`} value={p.prompt} onChange={e=>update(i,{prompt:e.target.value})}/>
      <label>Inicio <input type="number" min={0} value={p.start} placeholder="Auto" onChange={e=>update(i,{start:e.target.value})}/></label>
      <label>Fin <input type="number" min={-1} value={p.position} onChange={e=>update(i,{position:Number(e.target.value)})}/></label>
      {i>1 && <button onClick={() => setPrompts(prompts.filter((_,j)=>i!==j))}>Quitar</button>}
    </div>)}
    <div className="controls"><button disabled={prompts.length>=5} onClick={() => setPrompts([...prompts,{prompt:'',position:-1,start:''}])}>Añadir prompt</button>
      <button className="primary" disabled={busy} onClick={() => action(async () => {
        setBusy(true);try {setResult(await api('/ltdm','POST',{prompts:prompts.map(p=>({...p,start:p.start===''?null:Number(p.start)}))}));}
        finally {setBusy(false);}
      })}>{busy?'Calculando…':'Comparar trayectorias'}</button></div>
    {result && <>
      <div className="controls"><b>PCA conjunta</b><button onClick={()=>setFlat(!flat)}>{flat?'Mostrar 3D':'Mostrar 2D'}</button>
        <small>Varianza explicada {result.explained_variance.map(v=>(v*100).toFixed(1)+' %').join(' · ')}</small></div>
      <TrajectoryPlot coordinates={result.coordinates} flat={flat}/>
      {result.series.map((s,i) => <details key={i}><summary style={{color:plotColors[i]}}>{s.prompt} · span {s.span.join('–')}</summary>
        <div className="token-strip">{s.tokens.map((t,j) => <span className={j>=s.span[0]&&j<=s.span[1]?'active':''} key={j} title={String(s.ids[j])}>{j} {t}</span>)}</div>
        <table><thead><tr>{['Estado','L2','Paso','Longitud','cos dir','Ángulo rad','Ángulo / paso medio','Entropía'].map(k => <th key={k}>{k}</th>)}</tr></thead>
          <tbody>{s.metrics.map((m,j) => <tr key={j}><td>{j?`L${j-1}`:'Embedding'}</td>
            {[m.l2,m.step_norm,m.cumulative_length,m.cos_dir,m.turn_angle_rad,m.turn_per_mean_step,m.projection_entropy].map((v,k)=><td key={k}>{fmt(v)}</td>)}</tr>)}</tbody></table></details>)}
      {result.pairs.map(({pair,layers}) => <details key={pair.join('-')} open><summary>Divergencia {pair.map(i=>i+1).join(' ↔ ')} · espacio original</summary>
        <div className="hist" aria-label="Distancia euclídea por capa">{layers.map((l,i) => <i key={i}
          style={{height:`${l.euclidean*100/Math.max(1,...layers.map(x=>x.euclidean))}%`}} title={`Estado ${i} · ${fmt(l.euclidean)}`}/>)}</div>
        <table><thead><tr><th>Estado</th><th>Euclídea</th><th>Similitud coseno</th><th>Distancia coseno</th></tr></thead>
          <tbody>{layers.map((l,i)=><tr key={i}><td>{i?`L${i-1}`:'Embedding'}</td><td>{fmt(l.euclidean)}</td>
            <td>{fmt(l.cosine_similarity)}</td><td>{fmt(l.cosine_distance)}</td></tr>)}</tbody></table></details>)}
    </>}
  </div>;
}

function TrajectoryPlot({coordinates,flat}: {coordinates:TrajectoryResult['coordinates'];flat:boolean}) {
  const width = Math.max(1,...coordinates.flat(2).map(Math.abs));
  const points = coordinates.map(path => path.map(vec => vec.map(x => x*4/width) as [number,number,number]));
  const gl = document.createElement('canvas').getContext('webgl2');
  gl?.getExtension('WEBGL_lose_context')?.loseContext();
  if (flat || !gl) return <svg className="projection" viewBox="-5 -5 10 10" role="img" aria-label="PCA conjunta en 2D">
    {points.map((path,i)=><polyline key={i} points={path.map(([x,y])=>`${x},${-y}`).join(' ')} fill="none" stroke={plotColors[i]} strokeWidth=".055"/>)}</svg>;
  return <div className="projection"><Canvas frameloop="demand" camera={{position:[8,7,10]}}>
    <gridHelper args={[12,12,'#325674','#243447']}/><OrbitControls makeDefault/>
    {points.map((path,i)=><group key={i}><Line points={path} color={plotColors[i]} lineWidth={2}/>
      {path.map((point,j)=><mesh key={j} position={point}><sphereGeometry args={[.065,8,6]}/><meshBasicMaterial color={plotColors[i]}/></mesh>)}</group>)}
  </Canvas></div>;
}

type Experiment = {id:string;model:string;rows:{prompt:string;expected:string;difficulty:string;group:string;
  answer?:string;correct?:boolean|null;features?:Record<string,number>}[]};
export function Experiments({arch,action}: {arch:Architecture|null;action:Action}) {
  const [raw,setRaw] = useState('{"prompt":"¿Cuál es la capital de España?","expected":"Madrid","group":"capital-es","difficulty":"baja"}');
  const [format,setFormat] = useState('jsonl');
  const [seed,setSeed] = useState(0);
  const [state,setState] = useState<Experiment|null>(null);
  const [list,setList] = useState<{id:string;model:string}[]>([]);
  const [report,setReport] = useState<unknown>(null);
  const [busy,setBusy] = useState(false);
  const [stop,setStop] = useState<AbortController|null>(null);
  useEffect(()=>{action(async()=>setList(await api('/experiments')));},[action]);
  useEffect(()=>{setReport(null);},[state]);
  return <div className="content stack">{derived}<p>Hipótesis exploratoria. ¿Difieren las trayectorias de respuestas correctas e incorrectas?
    Las características se fijan al terminar prefill (lectura del prompt antes de responder). Agrupa variantes relacionadas con la misma columna <code>group</code>.</p>
    <div className="controls"><select aria-label="Experimento guardado" value={state?.id ?? ''} onChange={e=>{
      const id=e.target.value;if(id) action(async()=>setState(await api('/experiments/'+id)));else setState(null);
    }}><option value="">Experimento nuevo</option>{list.map(x=><option key={x.id} value={x.id}>{x.id.slice(0,8)} · {x.model}</option>)}</select>
      <select aria-label="Formato dataset" value={format} onChange={e=>setFormat(e.target.value)}><option>jsonl</option><option>csv</option></select>
      <input aria-label="Cargar dataset" type="file" accept=".jsonl,.csv" onChange={e=>{const f=e.target.files?.[0];if(f) action(async()=>{
        setRaw(await f.text());setFormat(f.name.toLowerCase().endsWith('.csv')?'csv':'jsonl');
      });}}/><label>Semilla bootstrap <input type="number" min={0} value={seed} onChange={e=>setSeed(Number(e.target.value))}/></label></div>
    <textarea aria-label="Dataset" rows={4} value={raw} onChange={e=>setRaw(e.target.value)}/>
    <div className="controls"><button disabled={!arch || busy} onClick={()=>action(async()=>{
      const item=await api<Experiment>('/experiments','POST',{data:raw,format,seed});setState(item);setList(x=>[item,...x]);
    })}>Importar dataset</button>
      <button className="primary" disabled={!state || !arch || busy || state.rows.every(r=>r.answer!==undefined)} onClick={()=>{
        if(!state)return;
        const abort=new AbortController();setStop(abort);
        action(async()=>{setBusy(true);try {
          let current=state;
          while(!abort.signal.aborted && current.rows.some(r=>r.answer===undefined)) {
            current=await api('/experiments/'+current.id+'/next','POST');setState(current);
          }
        } finally {setBusy(false);setStop(null);}});
      }}>{busy?'Procesando…':'Ejecutar / reanudar'}</button>
      <button disabled={!busy} onClick={()=>stop?.abort()}>Pausar lote</button>
      {state && <><button disabled={busy} onClick={()=>action(async()=>setReport(await api('/experiments/'+state.id+'/report')))}>Comparar grupos</button>
        <a className="button" href={'/api/experiments/'+state.id+'/export'}>Exportar JSON</a></>}</div>
    {state?.rows.map((r,i)=><article className="record" key={i}><div><b>{r.prompt}</b><small>{r.group} · {r.difficulty} · esperado {r.expected}</small>
      <p>{r.answer ?? 'Pendiente'}</p>{r.features && <small>{Object.entries(r.features).map(([k,v])=>`${k} ${concise(v)}`).join(' · ')}</small>}</div>
      {r.answer!==undefined && <div className="controls">{[true,false].map(flag=><button key={String(flag)} disabled={busy} className={r.correct===flag?'active':''}
        onClick={()=>action(async()=>setState(await api('/experiments/'+state.id+'/label','POST',{index:i,correct:flag})))}>{flag?'Correcta':'Incorrecta'}</button>)}</div>}</article>)}
    {report!==null && <><p>AUC descriptivo por dificultad y grupo, sin ajuste de clasificador. Compara los resultados con longitud, entropía y margen.</p>
      <pre>{JSON.stringify(report,null,2)}</pre></>}
  </div>;
}
