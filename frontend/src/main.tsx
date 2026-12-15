import {useCallback, useEffect, useMemo, useRef, useState} from 'react';
import type {ReactNode} from 'react';
import {createRoot} from 'react-dom/client';
import {create} from 'zustand';
import {Heatmap, makeNodes, Scene} from './Scene';
import {Lab, Lens, Trajectories, Experiments, Attention, Activations} from './Research';
import {api, concise, gib} from './types';
import type {Architecture, Done, Frame, Grid, Meta, ModelList, Status} from './types';
import {Training} from './Training';
import {TraceMap} from './Network';
import './style.css';
import './lab.css';

type View = 'Entrenar'|'Mapas'|'Escena'|'Modelos'|'Atención'|'Activaciones'|'Logit Lens'|'Intervención'|'LTDM'|'Experimentos'|'Trazas'|'Rendimiento'|'Ajustes';
type Selection = {layer: number; module: string; tensor: string; level: number};
const useSelection = create<Selection & {select: (partial: Partial<Selection>) => void}>(set => ({
  layer: 0, module: '', tensor: '', level: 0, select: partial => set(partial),
}));
const views: [View, string][] = [['Escena','◇'], ['Entrenar','↗︎'], ['Mapas','◉'], ['Modelos','▤'], ['Atención','◎'], ['Activaciones','▥'], ['Logit Lens','⊞'],
  ['Intervención','±'], ['LTDM','∿'], ['Experimentos','⌬'], ['Trazas','☷'], ['Rendimiento','◴'], ['Ajustes','⚙︎']];

export function Badge({type}: {type: string}) {return <span className={`badge ${type.toLowerCase()}`}>{type}</span>;}
function Panel({title, extra, children, className = ''}: {title: string; extra?: ReactNode; children: ReactNode; className?: string}) {
  return <section className={`panel ${className}`}><header className="panel-title"><h2>{title}</h2>{extra}</header>{children}</section>;
}

function readableToken(text: string) {
  return text.replace(/\n/g, '↵').replace(/\r/g, '␍').replace(/\t/g, '⇥').replace(/^ +/, spaces => '␠'.repeat(spaces.length));
}

function ModelManager({models, selected, setSelected, loading, load, unload, action, refresh}: {
  models: ModelList|null; selected: string; setSelected: (s: string) => void; loading: boolean;
  load: () => void; unload: () => void; action: (work: () => Promise<unknown>) => void; refresh: () => void;
}) {
  const [repo, setRepo] = useState('Qwen/Qwen2.5-0.5B-Instruct');
  const [custom, setCustom] = useState('');
  const progress = models?.download;
  return <div className="content stack">
    <Badge type="REAL"/>
    <h3>Modelos locales</h3>
    <p>Selecciona un checkpoint (pesos guardados en formato Safetensors). El motor mantiene un modelo activo en CPU FP32.</p>
    <div className="controls"><select aria-label="Modelo local" value={selected} onChange={e => setSelected(e.target.value)}>
      <option value="">Selecciona un checkpoint</option>
      {models?.local.map(m => <option value={m.key} key={m.key}>{m.model} {m.revision?.slice(0, 7)}</option>)}
    </select><button className="primary" disabled={!selected || loading} onClick={load}>{loading ? 'Cargando…' : 'Cargar modelo'}</button>
    <button disabled={loading} onClick={unload}>Descargar de RAM</button><button onClick={refresh}>Actualizar lista</button></div>
    <h3>Importar desde Hugging Face</h3>
    <div className="controls"><input aria-label="Repositorio HF" list="models" value={repo} onChange={e => setRepo(e.target.value)}/>
      <datalist id="models">{models?.curated.map(m => <option key={m} value={m}/>)}</datalist>
      <button disabled={progress?.status === 'running'} onClick={() => action(async () => {await api('/download','POST',{key:repo}); refresh();})}>Iniciar descarga</button>
      <button disabled={progress?.status !== 'running'} onClick={() => action(async () => {await api('/download/stop','POST'); refresh();})}>Cancelar descarga</button>
    </div>
    {progress?.status && <div className="readout"><b>{progress.status}</b> {progress.file} {progress.received !== undefined && gib(progress.received)}
      {progress.total ? <progress max={progress.total} value={progress.received ?? 0}/> : null} {progress.error}</div>}
    <h3>Directorio local</h3><p>Coloca los archivos en una subcarpeta de <code>data/models</code> e introduce su ruta relativa.</p>
    <div className="controls"><input aria-label="Directorio relativo" value={custom} onChange={e => setCustom(e.target.value)}/>
      <button disabled={!custom} onClick={() => setSelected(custom)}>Seleccionar ruta</button>
      {custom && custom === selected && <code>{custom}</code>}</div>
  </div>;
}

function Tree({arch, selection, pickModule, pickTensor}: {arch: Architecture|null; selection: Selection;
  pickModule: (id: string, level?: number) => void; pickTensor: (id: string) => void}) {
  const [query, setQuery] = useState('');
  const filtered = query.trim().toLowerCase();
  const tensors = Object.values(arch?.tensors ?? {});
  const renderTensor = (id: string, short = false) => <button key={id} title={id}
    aria-label={short ? id.split('.').slice(-2).join('.') : id}
    className={`tree-row tensor-row ${selection.tensor === id ? 'selected' : ''}`} onClick={() => pickTensor(id)}>
    <span className="tree-icon">▦</span><span>{short ? id.split('.').slice(-2).join('.') : id}</span></button>;
  if (!arch) return <div className="empty small">Carga un modelo para explorar sus módulos.</div>;
  const selectedBlock = arch.blocks[selection.layer];
  return <div className="tree-inner">
    <input className="search" aria-label="Buscar tensor" placeholder="Buscar módulo o tensor…" value={query} onChange={e => setQuery(e.target.value)}/>
    {filtered ? <div className="tree-scroll">{tensors.filter(t => t.id.toLowerCase().includes(filtered)).map(t => renderTensor(t.id))}
      {Object.keys(arch.modules).filter(id => id.toLowerCase().includes(filtered)).map(id => <button key={id} className="tree-row" onClick={() => pickModule(id, 1)}>{id}</button>)}</div> :
      <div className="tree-scroll">
        <button className="tree-row model-tree" onClick={() => pickModule('', 0)}><span className="tree-icon">◇</span>{arch.class}</button>
        <button className={`tree-row ${selection.module === arch.embedding ? 'selected' : ''}`} onClick={() => pickModule(arch.embedding, 0)}>▹ Embeddings</button>
        {selection.module === arch.embedding && tensors.filter(t => t.module === arch.embedding).map(t => renderTensor(t.id, true))}
        {arch.blocks.map((id, i) => <div key={id}>
          <button className={`tree-row ${id === selectedBlock && selection.level > 0 ? 'selected' : ''}`} onClick={() => pickModule(id, 1)}>
            <span className="tree-icon">{id === selectedBlock && selection.level > 0 ? '▾' : '▹'}</span><span>Bloque {String(i).padStart(2, '0')}</span>
          </button>
          {id === selectedBlock && selection.level > 0 && <div className="tree-branch">
            {Object.keys(arch.modules).filter(name => name.startsWith(id + '.') && name.split('.').length === id.split('.').length + 1)
              .map(name => <div key={name}><button className={`tree-row ${selection.module === name ? 'selected' : ''}`}
                onClick={() => pickModule(name, 1)}>{name.split('.').at(-1)}</button>
              {selection.module.startsWith(name) && tensors.filter(t => t.module === name || t.module.startsWith(name + '.')).map(t => renderTensor(t.id, true))}
              {selection.module.startsWith(name) && name.endsWith(arch.attention) &&
                <small className="branch-note">{arch.heads} Q · {arch.kv_heads} KV · {arch.head_dim} dim/cabeza</small>}</div>)}
          </div>}
        </div>)}
        {[arch.norm, arch.output].map(id => <div key={id}><button className="tree-row" onClick={() => pickModule(id, 0)}>▹ {id}</button>
          {selection.module === id && tensors.filter(t => t.module === id).map(t => renderTensor(t.id, true))}</div>)}
      </div>}
  </div>;
}

function TensorInspector({arch, selection, grid, coord, setCoord, value, setValue, limit, error, educational}: {
  arch: Architecture|null; selection: Selection; grid: Grid|null; coord: string; setCoord: (v: string) => void;
  value: number|string|null; setValue: (v: number|string|null) => void; limit: number;
  error: (e: unknown) => void; educational: boolean;
}) {
  const tensor = arch?.tensors[selection.tensor];
  const module = arch?.modules[selection.module];
  const [stats, setStats] = useState<Record<string, unknown> | null>(null);
  const [busy, setBusy] = useState(false);
  const [neuron, setNeuron] = useState('0');
  const [fragment, setFragment] = useState<Grid|null>(null);
  const [connections, setConnections] = useState<{connections: Record<string, {axis: number; sample: Grid; bias: number|null}>}|null>(null);
  useEffect(() => {setStats(null); setConnections(null); setFragment(null);}, [selection.tensor, selection.layer, arch?.key]);
  const query = '/tensor?name=' + encodeURIComponent(selection.tensor);
  const sampleClick = useCallback((r: number, c: number, v: number|string) => {
    setCoord(tensor?.shape.length === 2 ? `${r},${c}` : String(c)); setValue(v);
  }, [setCoord, setValue, tensor]);
  const kind = module?.type ?? arch?.class ?? '';
  return <div className="inspector-inner stack">
    {arch ? <><div className="keyline"><Badge type="REAL"/><code>{selection.tensor || selection.module || arch.class}</code></div>
      {tensor ? <>
        <dl><dt>Shape (dimensiones)</dt><dd>{tensor.shape.join(' × ')}</dd><dt>Dtype (precisión)</dt><dd>{tensor.dtype.replace('torch.', '')}</dd>
          <dt>Device (equipo)</dt><dd>{tensor.device}</dd><dt>Elementos</dt><dd>{tensor.elements.toLocaleString('es-ES')}</dd>
          <dt>Tamaño</dt><dd>{(tensor.bytes / 2**20).toFixed(2)} MiB</dd><dt>Tipo</dt><dd>{tensor.kind}</dd>
          <dt>Compartido</dt><dd>{tensor.aliases.join(', ') || 'No'}</dd></dl>
        <label>Coordenadas <input aria-label="Coordenadas" value={coord} onChange={e => {setCoord(e.target.value); setValue(null);}} placeholder={tensor.shape.map(() => '0').join(',')}/></label>
        <button onClick={() => {
          if (!/^\s*\d+(\s*,\s*\d+)*\s*$/.test(coord)) {error('Indica índices enteros separados por comas.'); return;}
          const suffix = coord.split(',').map(p => '&at=' + p.trim()).join('');
          api<{value: number|string}>(query.replace('?', '/value?') + suffix).then(r => setValue(r.value)).catch(error);
        }}>Consultar valor</button>
        {value !== null && <output className="readout" data-testid="coordinate-value"><code>[{coord}] = {String(value)}</code></output>}
        {grid && <><Heatmap matrix={grid} onCell={sampleClick}/>
          <small>{grid.represented.toLocaleString()} de {grid.total.toLocaleString()} · {grid.method} · límite {limit}</small></>}
        <button onClick={() => {
          const [first, second] = coord.split(',').map(p => p.trim());
          const row = tensor.shape.length===1 ? '0' : first;
          const col = tensor.shape.length===1 ? first : second;
          if (!/^\d+$/.test(row) || !col || !/^\d+$/.test(col)) {error('Indica coordenadas válidas para el fragmento.');return;}
          api<Grid>(query.replace('?', '/fragment?') + `&row=${row}&col=${col}`).then(setFragment).catch(error);
        }}>Ver fragmento desde coordenada</button>
        {fragment && <><Heatmap matrix={fragment} onCell={sampleClick}/><small>{fragment.method} · {fragment.represented} valores</small></>}
        <div className="controls"><button disabled={busy} onClick={async () => {
          setBusy(true); try {setStats(await api(query.replace('?', '/statistics?')));} catch (e) {error(e);} finally {setBusy(false);}
        }}>{busy ? 'Calculando…' : 'Calcular estadísticas'}</button>
        <a className="button" href={'/api' + query.replace('?', '/export?')}>CSV limitado</a></div>
        {stats && <><Badge type="DERIVED"/><dl>{Object.entries(stats).filter(([,v]) => typeof v === 'number' || v === null)
          .map(([k,v]) => <div className="contents" key={k}><dt>{k}</dt><dd>{v === null ? 'Indefinido' : concise(v as number)}</dd></div>)}</dl>
          <small>Percentiles muestrales {JSON.stringify(stats.percentiles)}</small>
          <div className="hist" aria-label="Histograma muestral">{(stats.histogram as {counts: number[]}).counts.map((n,i,arr) =>
            <i key={i} style={{height: `${100 * n / Math.max(1, ...arr)}%`}} title={String(n)}/>)}</div></>}
      </> : <dl><dt>Clase</dt><dd>{kind}</dd><dt>Bloques</dt><dd>{arch.blocks.length}</dd><dt>Dimensión</dt><dd>{arch.hidden}</dd>
        <dt>Q / KV (cabezas)</dt><dd>{arch.heads} / {arch.kv_heads}</dd><dt>Parámetros</dt><dd>{arch.elements.toLocaleString('es-ES')}</dd>
        <dt>Bias (sesgo aditivo)</dt><dd>{module?.bias === null || module?.bias === undefined ? 'No aplica al módulo' : module.bias ? 'Explícito' : 'Sin bias'}</dd>
        <dt>Activación MLP</dt><dd>{arch.activation}</dd></dl>}
      {educational && <div className="readout"><Badge type="CONCEPTUAL"/><p>{kind.includes('Norm')
        ? 'Normalización (estabiliza la escala de la señal). RMSNorm usa la raíz de la media cuadrática y un vector aprendido. LayerNorm centra y escala por dimensión de características.'
        : selection.module===arch.embedding ? 'Embedding (convierte el identificador de un token en el vector inicial que usa la red).'
        : selection.module===arch.output ? 'LM Head (asigna una puntuación a cada posible token siguiente).'
        : selection.module.includes(arch.attention) ? 'Q (qué busca cada posición), K (qué ofrece para comparar) y V (información que transmite). Softmax(QKᵀ/√d + máscara) multiplica los valores V. En GQA, varias cabezas Q comparten K y V.'
        : selection.module.includes(arch.mlp) ? 'MLP (transforma la información de cada token). Up amplía el vector, gate controla qué pasa cuando existe y down recupera la dimensión original.'
        : 'Residual (información que continúa entre bloques). La atención recoge contexto y la MLP (red interna del bloque) transforma cada posición.'}</p></div>}
      <details><summary>Conexiones de neurona MLP</summary><div className="controls"><input aria-label="Índice de neurona" type="number" min="0" value={neuron} onChange={e => setNeuron(e.target.value)}/>
        <button onClick={() => api<typeof connections>(`/neuron?layer=${selection.layer}&index=${neuron}`).then(setConnections).catch(error)}>Inspeccionar</button></div>
        {connections && Object.entries(connections.connections).map(([name, data]) => <div className="readout" key={name}><code>{name}</code>
          <small> Eje {data.axis} · {data.sample.represented}/{data.sample.total} · bias {data.bias ?? 'sin bias por neurona'}</small>
          <Heatmap matrix={data.sample} onCell={(_, c, v) => setValue(`${name} [${c}] = ${v}`)}/></div>)}</details>
    </> : <div className="empty small"><Badge type="UNAVAILABLE"/><p>Selecciona un modelo, módulo o tensor.</p></div>}
  </div>;
}

function Timeline({meta, frames, done, frame, cursor, eventIndex, setEventIndex, cursorTo, playing, setPlaying, run, stop,
  active, error, mode, layer, selectLayer}: {
  meta: Meta|null; frames: Frame[]; done: Done|null; frame: Frame|undefined; cursor: number; eventIndex: number;
  setEventIndex: (i: number) => void; cursorTo: (i: number) => void; playing: boolean; setPlaying: (v: boolean) => void;
  run: (prompt: string, capture: string, count: number) => void; stop: () => void; active: boolean;
  error: (e: unknown) => void; mode: 'LIVE'|'REPLAY'; layer: number; selectLayer: (layer: number) => void;
}) {
  const [prompt, setPrompt] = useState('¿Cuál es la capital de España?');
  const [profile, setProfile] = useState('STANDARD');
  const [tokens, setTokens] = useState(32);
  const [speed, setSpeed] = useState(2);
  const [breakpoint, setBreakpoint] = useState('');
  const [capture, setCapture] = useState<Grid|null>(null);
  const event = frame?.events[eventIndex];
  useEffect(() => {
    if (!playing || !frame) return;
    const timer = window.setTimeout(() => {
      if (eventIndex + 1 < frame.events.length) {
        const next = eventIndex + 1;
        setEventIndex(next);
        if (breakpoint !== '' && frame.events[next].name === `L${breakpoint}.residual`) setPlaying(false);
      } else if (cursor + 1 < frames.length) cursorTo(cursor + 1);
      else if (done) setPlaying(false);
    }, 1000 / speed);
    return () => clearTimeout(timer);
  }, [playing, frame, eventIndex, cursor, frames.length, done, breakpoint, speed, setEventIndex, cursorTo, setPlaying]);
  useEffect(() => {setCapture(null);}, [meta?.id, frame?.step, event?.name]);
  const navigateLayer = (offset: number) => {
    const next = Math.max(0, Math.min((meta?.blocks.length ?? 1) - 1, layer + offset));
    selectLayer(next);
    const index = frame?.events.findIndex(e => e.name === `L${next}.residual`) ?? -1;
    if (index >= 0) setEventIndex(index);
    setPlaying(false);
  };
  return <Panel className="timeline" title="Inferencia y línea temporal" extra={<span className="modes">
    <Badge type={mode}/><Badge type={meta ? 'REAL' : 'UNAVAILABLE'}/></span>}>
    <form className="prompt-row" onSubmit={e => {e.preventDefault(); run(prompt, profile, tokens);}}>
      <input aria-label="Prompt" value={prompt} onChange={e => setPrompt(e.target.value)} required maxLength={8192}/>
      <select aria-label="Perfil de captura" value={profile} onChange={e => setProfile(e.target.value)}>
        {['LIGHT','STANDARD','RESEARCH'].map(p => <option key={p}>{p}</option>)}</select>
      <input aria-label="Máximo de tokens" type="number" min="1" max="32" value={tokens} onChange={e => setTokens(Number(e.target.value))}/>
      <button className="primary" disabled={active}>▶ Ejecutar</button>
      <button type="button" disabled={!active} onClick={stop}>■ Stop</button>
    </form>
    {meta && <>
      <div className="trace-prompt"><small>Prompt registrado · {meta.request.profile}</small> <code>{meta.request.prompt}</code></div>
      <div className="token-strip" aria-label="Tokens de entrada">{meta.pieces.map((p,i) =>
        <span key={i} title={`Posición ${i} · ID ${meta.input_ids[i]} · pieza ${p}`}>{readableToken(meta.display_pieces?.[i] ?? p)} <small>{meta.input_ids[i]}</small></span>)}</div>
      <div className="transport">
        <button disabled={!frame} onClick={() => {setPlaying(false);cursorTo(0);}}>Reiniciar</button>
        <button aria-label="Token anterior" disabled={cursor <= 0} onClick={() => {setPlaying(false);cursorTo(cursor-1);}}>« Token</button>
        <button aria-label="Paso anterior" disabled={!frame || (eventIndex === 0 && cursor === 0)} onClick={() => {
          setPlaying(false);
          if (eventIndex > 0) setEventIndex(eventIndex-1);
          else {cursorTo(cursor-1);setEventIndex(frames[cursor-1].events.length-1);}
        }}>‹ Paso</button>
        <button disabled={!frame} onClick={() => setPlaying(!playing)}>{playing ? 'Ⅱ Pausar' : '▷ Reproducir'}</button>
        <button aria-label="Paso siguiente" disabled={!frame || (eventIndex + 1 >= frame.events.length && cursor + 1 >= frames.length)} onClick={() => {
          setPlaying(false); if (frame && eventIndex + 1 < frame.events.length) setEventIndex(eventIndex+1); else cursorTo(cursor+1);
        }}>Paso ›</button>
        <button aria-label="Token siguiente" disabled={cursor + 1 >= frames.length} onClick={() => {setPlaying(false);cursorTo(cursor+1);}}>Token »</button>
        <button disabled={!frame} onClick={() => navigateLayer(-1)}>‹ Capa</button>
        <button disabled={!frame} onClick={() => navigateLayer(1)}>Capa ›</button>
        <label>Velocidad <select value={speed} onChange={e => setSpeed(Number(e.target.value))}><option value={.5}>Lenta</option><option value={2}>2 pasos/s</option><option value={8}>8 pasos/s</option><option value={20}>20 pasos/s</option></select></label>
        <label>Breakpoint <select value={breakpoint} onChange={e => setBreakpoint(e.target.value)}><option value="">Ninguno</option>
          {meta.blocks.map((p,i) => <option key={p} value={i}>L{i}</option>)}</select></label>
      </div>
      <div className="event-strip"><div className="token-strip" aria-label="Tokens generados">{frames.map((f,i) =>
        <button key={f.step} className={i === cursor ? 'active' : ''} title={f.piece} onClick={() => {setPlaying(false);cursorTo(i);}}>
          {readableToken(f.display_piece ?? f.piece)} <small>{f.token}</small></button>)}</div>
        {frame && <small>{frame.phase.toUpperCase()} · KV {frame.kv_tokens} · posición {frame.position} · {frame.elapsed_ms.toFixed(1)} ms</small>}
      </div>
      {frame && <div className="activation-strip" aria-label="Activaciones por evento">{frame.events.map((e,i) =>
        <button key={e.name} aria-pressed={i===eventIndex} className={i===eventIndex ? 'active' : ''}
          title={`${e.name} · L2 ${concise(e.l2)}`} onClick={() => {setPlaying(false);setEventIndex(i);}}>{e.name}</button>)}</div>}
      {event && <div className="activation-meta"><Badge type="DERIVED"/><code>{event.name}</code><span>{event.shape.join(' × ')}</span>
        {event.scope && <small>{event.scope === 'last_token' ? 'Último token del forward' : 'Tensor completo'}</small>}
        <span>Norma L2 {concise(event.l2)}</span><span>Media {concise(event.mean)}</span><span>Máx. absoluto {concise(event.max_abs)}</span>
        {event.stored && <button onClick={() => api<{sample: Grid}>(`/traces/${meta.id}/${frame?.step}/tensor?name=${encodeURIComponent(event.name)}`)
          .then(r => setCapture(r.sample)).catch(error)}>Ver valores de activación</button>}</div>}
      {capture && <div className="capture-preview"><Badge type={capture.provenance ?? 'REAL'}/><Heatmap matrix={capture} onCell={(r,c,v) => setCoordOutput(`[${r},${c}] = ${v}`)}/><output id="capture-coordinate"/>
        <small>{capture.represented}/{capture.total} · {capture.method}</small></div>}
      {frame && <details className="step-distribution"><summary>Logits y softmax del paso {frame.step + 1} · token elegido {frame.token}</summary>
        <Badge type="REAL"/> Logits <Badge type="DERIVED"/> Probabilidades · entropía {concise(frame.distribution.entropy)} nats
        <table><thead><tr><th>Token</th><th>ID</th><th>Logit</th><th>P</th></tr></thead><tbody>
          {frame.distribution.top.map(token => <tr key={token.id}>
            <td><code>{JSON.stringify(token.text)}</code></td><td>{token.id}</td><td>{concise(token.logit)}</td>
            <td>{(token.p * 100).toFixed(4)} %</td></tr>)}</tbody></table>
      </details>}
      <div className="result"><strong>Salida <small>{done?.status ?? (active ? 'en ejecución' : '')}</small></strong>
        <output data-testid="response">{frame?.text || done?.text || (active ? 'Esperando prefill…' : '∅')}</output>{done?.error && <span className="error">{done.error}</span>}</div>
      {done?.text && frame?.text !== done.text && <div className="result"><strong>Salida final</strong><output>{done.text}</output>
        <button onClick={() => {setPlaying(false);cursorTo(frames.length-1);}}>Ir al último token</button></div>}
    </>}
  </Panel>;
}

function setCoordOutput(value: string) {
  const element = document.getElementById('capture-coordinate');
  if (element) element.textContent = value;
}

function App() {
  const selection = useSelection();
  const [view, setView] = useState<View>('Escena');
  const [arch, setArch] = useState<Architecture|null>(null);
  const [status, setStatus] = useState<Status|null>(null);
  const [models, setModels] = useState<ModelList|null>(null);
  const [backends, setBackends] = useState<Record<string,{installed:boolean;status:string}>>({});
  const [selectedModel, setSelectedModel] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorText, setErrorText] = useState('');
  const [limit, setLimit] = useState(1024);
  const [grid, setGrid] = useState<Grid|null>(null);
  const [coord, setCoord] = useState('');
  const [value, setValue] = useState<number|string|null>(null);
  const [meta, setMeta] = useState<Meta|null>(null);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [cursor, setCursor] = useState(0);
  const [eventIndex, setEvent] = useState(0);
  const [done, setDone] = useState<Done|null>(null);
  const [mode, setMode] = useState<'LIVE'|'REPLAY'>('LIVE');
  const [active, setActive] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [saved, setSaved] = useState<Meta[]>([]);
  const [flat, setFlat] = useState(false);
  const [ortho, setOrtho] = useState(false);
  const [rev, setRev] = useState(0);
  const [fps, setFps] = useState<number|null>(null);
  const [hidden, setHidden] = useState<string[]>([]);
  const [edges, setEdges] = useState(true);
  const [edgeLimit, setEdgeLimit] = useState(64);
  const [education, setEducation] = useState(true);
  const [training,setTraining]=useState(false);
  const stage = useRef<HTMLElement>(null);
  const socket = useRef<WebSocket|null>(null);
  const frame = frames[cursor];
  const event = frame?.events[eventIndex]?.name ?? '';
  const nodes = useMemo(() => makeNodes(arch, selection.level, selection.layer, frame, event, hidden),
    [arch, selection.level, selection.layer, frame, event, hidden]);
  const error = useCallback((e: unknown) => setErrorText(e instanceof Error ? e.message : String(e)), []);
  const action = useCallback((work: () => Promise<unknown>) => {setErrorText(''); void work().catch(error);}, [error]);
  const refresh = useCallback(() => api<ModelList>('/models').then(data => {
    setModels(data); setSelectedModel(prev => prev || data.local[0]?.key || '');
  }).catch(error), [error]);
  useEffect(() => {
    const poll = () => {api<Status>('/status').then(setStatus).catch(error);};
    poll(); void refresh();
    void api<Architecture>('/architecture').then(setArch).catch(() => undefined);
    const timer = window.setInterval(poll, 1800);
    return () => clearInterval(timer);
  }, [refresh, error]);
  useEffect(() => {
    if (view === 'Trazas') action(() => api<Meta[]>('/traces').then(setSaved));
    if (view === 'Rendimiento') action(() => api<typeof backends>('/backends').then(setBackends));
    if (view === 'Modelos') {
      const interval = window.setInterval(refresh, 1200);
      return () => clearInterval(interval);
    }
  }, [view, action, refresh]);
  useEffect(() => {
    setGrid(null); setValue(null);
    if (!arch || !selection.tensor) return;
    let live = true;
    setCoord(arch.tensors[selection.tensor]?.shape.map(() => '0').join(',') ?? '');
    void api<Grid>(`/tensor?name=${encodeURIComponent(selection.tensor)}&limit=${limit}`)
      .then(result => {if (live) setGrid(result);}).catch(e => {if (live) error(e);});
    return () => {live = false;};
  }, [selection.tensor, arch, limit, error]);
  const cursorTo = useCallback((next: number) => {setCursor(Math.max(0,next)); setEvent(0);}, []);
  const pickModule = (module: string, level = selection.level === 0 ? 1 : selection.level) => {
    const layer = arch?.blocks.findIndex(id => module === id || module.startsWith(id + '.')) ?? -1;
    const matching = arch?.tensors[module + '.weight'];
    const outside = arch && [arch.embedding,arch.norm,arch.output].includes(module);
    selection.select({module, layer: layer >= 0 ? layer : selection.layer,
      tensor: level > 1 && matching ? matching.id : '', level: outside || !module ? 0 : level});
  };
  const pickTensor = (id: string) => {
    const module = arch?.tensors[id]?.module ?? '';
    const layer = arch?.blocks.findIndex(path => module === path || module.startsWith(path + '.')) ?? -1;
    selection.select({tensor:id, module, level:2, layer:layer >= 0 ? layer : selection.layer});
  };
  const load = () => action(async () => {
    setLoading(true);
    try {const loaded = await api<Architecture>('/model/load','POST',{key:selectedModel}); setArch(loaded);
      selection.select({layer:0, module:'', tensor:'', level:0}); setView('Escena');
    } finally {setLoading(false);}
  });
  const unload = () => action(async () => {await api('/model/unload','POST'); setArch(null);
    selection.select({layer:0,module:'',tensor:'',level:0});});
  const replay = (id: string) => action(async () => {
    const result = await api<{meta:Meta;frames:Frame[];done:Done|null}>('/traces/' + id);
    socket.current?.close(); setMeta(result.meta); setFrames(result.frames); setDone(result.done); cursorTo(0);
    setMode('REPLAY'); setPlaying(false); setView('Escena');
  });
  const run = (prompt: string, profile: string, max_new: number) => action(async () => {
    if (!arch) {setView('Modelos'); throw new Error('Carga un modelo antes de ejecutar.');}
    setActive(true);
    let started: Meta;
    try {started = await api('/runs','POST',{prompt,profile,max_new,layer:selection.layer});}
    catch (e) {setActive(false); throw e;}
    setMeta(started); setFrames([]); setDone(null); cursorTo(0); setPlaying(true); setMode('LIVE');
    socket.current?.close();
    const ws = new WebSocket(`ws://${window.location.host}/api/live/${started.id}`);
    socket.current = ws;
    ws.onmessage = message => {
      if (socket.current !== ws) return;
      const data = JSON.parse(message.data) as Frame | {done: Done};
      if ('done' in data) {setDone(data.done); setActive(false);}
      else setFrames(prev => [...prev, data]);
    };
    ws.onerror = () => error('Conexión de la traza interrumpida. El registro queda en la biblioteca.');
    ws.onclose = () => {if (socket.current === ws) setActive(false);};
  });
  const inspector = <Panel title="Inspector contextual" className="inspector"><TensorInspector arch={arch} selection={selection}
    grid={grid} coord={coord} setCoord={setCoord} value={value} setValue={setValue} limit={limit} error={error} educational={education}/></Panel>;
  const sceneName = view === 'Escena' ? 'Visualizador neuronal' : view === 'Modelos' ? 'Gestor de modelos' : view;
  return <div className="app">
    <header className="top"><div className="brand"><div className="logo" aria-hidden="true"><svg width="40" height="40" viewBox="0 0 40 40">{[0,1,2].map(i=><path key={i} d={`M3 ${13+7*i} L20 ${5+7*i} L37 ${13+7*i} L20 ${21+7*i}Z`} fill="#0c1a28" stroke={['#8faafa','#79c8ec','#6ae4cb'][i]} strokeWidth="2"/>)}</svg></div>
      <div><h1>NeuroScope</h1><p>Laboratorio de redes neuronales</p></div></div>
      <div className="status"><span><i className={arch ? 'online' : ''}/>{arch ? arch.key.split('/')[0].replace('--',' / ') : 'Sin modelo activo'}</span>
        <span>PyTorch CPU <b>{arch?.dtype.replace('torch.','') ?? 'FP32'}</b></span>
        <span>RAM <b>{status ? gib(status.rss) : '—'}</b></span><span>{training ? 'Entrenando' : active ? 'Ejecutando' : loading ? 'Cargando' : status?.busy ? 'En uso' : 'En espera'}</span></div></header>
    <nav className="tabs" aria-label="Espacios del laboratorio">{views.map(([name,icon]) =>
      <button aria-pressed={name===view} className={name===view ? 'active' : ''} key={name} onClick={() => setView(name)}><span aria-hidden="true">{icon}</span>{name}</button>)}</nav>
    {errorText && <div role="alert" className="error banner">{errorText}<button aria-label="Cerrar error" onClick={() => setErrorText('')}>×</button></div>}
    <main className={view==='Entrenar'?'training-open':''}>
      <div hidden={view!=='Entrenar'}><Training key={arch?.key} arch={arch} openModels={()=>setView('Modelos')} onBusy={setTraining}/></div>
      <div className="workspace">
        <Panel title="Arquitectura" className="tree" extra={<Badge type={arch ? 'REAL' : 'UNAVAILABLE'}/>}>
          <Tree arch={arch} selection={selection} pickModule={pickModule} pickTensor={pickTensor}/>
        </Panel>
        <Panel title={sceneName} className="stage" extra={view==='Escena' && <Badge type={selection.level >= 2 ? 'REAL' : 'CONCEPTUAL'}/>}>
          {view === 'Escena' && <section className="stage-body" ref={stage}>
            <div className="stage-tools">
              <div className="segmented">{['Global','Bloque','Matriz','Valor'].map((name,i) => <button key={name}
                className={selection.level===i ? 'active' : ''} disabled={i>1 && !selection.tensor}
                onClick={() => selection.select({level:i})}>{name}</button>)}</div>
              <div className="controls"><button onClick={() => setFlat(!flat)}>{flat ? '2D ✓' : '3D ✓'}</button>
                <button onClick={() => setOrtho(!ortho)} disabled={flat}>{ortho ? 'Ortográfica' : 'Perspectiva'}</button>
                <button disabled={flat} onClick={() => setRev(rev+1)}>Centrar</button>
                <button onClick={() => {const work = document.fullscreenElement ? document.exitFullscreen() : stage.current?.requestFullscreen();
                  void work?.catch(error);}}>Pantalla completa</button></div>
            </div>
            {arch ? selection.level === 3 ? <div className="empty"><Badge type="REAL"/><h3>Coordenada del tensor</h3>
              <code>{selection.tensor}</code><p>Usa el inspector para consultar una coordenada o elige una celda del mapa.</p>
              {value !== null && <output>[{coord}] = {String(value)}</output>}</div> :
              <Scene nodes={nodes} matrix={selection.level === 2 ? grid : null} selected={selection.module} onSelect={pickModule}
                onCell={(r,c,v) => {setCoord(arch.tensors[selection.tensor]?.shape.length===2 ? `${r},${c}` : String(c)); setValue(v);}}
                flat={flat} orthographic={ortho} revision={rev} connections={edges && selection.level===0 ? edgeLimit : 0} onFps={setFps}/> :
              <div className="empty model-empty"><div className="empty-mark">⌬</div><h3>Explora un modelo real</h3>
                <p>Carga el checkpoint local para navegar por sus capas y ejecutar una inferencia instrumentada.</p>
                <button className="primary" disabled={!selectedModel || loading} onClick={load}>{loading ? 'Cargando…' : 'Cargar Qwen local'}</button>
                <button onClick={() => setView('Modelos')}>Abrir gestor de modelos</button></div>}
            <div className="stage-footer">
              {arch && <span>{selection.level === 2 && grid ? `${grid.represented.toLocaleString()} / ${grid.total.toLocaleString()} · ${grid.method}`
                : selection.level === 0 ? `${arch.blocks.length} bloques · ${arch.heads} cabezas Q · ${arch.kv_heads} KV`
                : `Bloque ${selection.layer} · ${nodes.length} componentes`}</span>}
      {frame && selection.level===0 && <span className="legend">Cian · norma L2 relativa al máximo de bloques <Badge type="DERIVED"/></span>}
              {arch && edges && !flat && selection.level===0 && edgeLimit < nodes.length-1 &&
                <span>{edgeLimit} de {nodes.length-1} conexiones en orden de ejecución</span>}
              {selection.level===2 && <span className="legend">Azul − · gris ≈ 0 · verde +</span>}
              {fps !== null && !flat && <span data-testid="fps">{fps} FPS durante interacción</span>}
            </div>
          </section>}
          {view==='Mapas' && (arch ? <TraceMap arch={arch} frames={meta?.model===arch.key ? frames:[]} cursor={cursor}
            select={i=>pickModule(arch.blocks[i],1)} layer={selection.layer} move={i=>{setPlaying(false);cursorTo(i)}}/> : <div className="empty"><p>Carga un modelo para explorar sus bloques.</p><button onClick={()=>setView('Modelos')}>Ir a Modelos</button></div>)}
          {view === 'Modelos' && <ModelManager models={models} selected={selectedModel} setSelected={setSelectedModel}
            loading={loading} load={load} unload={unload} action={action} refresh={refresh}/>}
          {view === 'Atención' && <Attention meta={meta} frame={frame} action={action}/>}
          {view === 'Activaciones' && <Activations meta={meta} frame={frame} action={action}/>}
          {view === 'Logit Lens' && <Lens meta={meta} frame={frame} action={action}/>}
          {view === 'Intervención' && <Lab arch={arch} selection={selection} action={action}/>}
          {view === 'LTDM' && <Trajectories arch={arch} action={action}/>}
          {view === 'Experimentos' && <Experiments arch={arch} action={action}/>}
          {view === 'Trazas' && <div className="content stack"><Badge type="REAL"/><p>Las trazas se guardan automáticamente durante la ejecución.</p>
            {saved.length===0 && <p>No hay trazas registradas.</p>}{saved.map(item => <article className="record" key={item.id}>
              <div><b>{item.request.prompt}</b><small>{new Date(item.created).toLocaleString('es-ES')} · {item.request.profile} · {item.model.split('/')[0]}</small></div>
              <button onClick={() => replay(item.id)} disabled={active}>Reproducir traza</button></article>)}</div>}
          {view === 'Rendimiento' && <div className="content stack"><Badge type="REAL"/><dl>
            <dt>Memoria del proceso</dt><dd>{status ? gib(status.rss) : '—'}</dd><dt>RAM disponible</dt><dd>{status ? gib(status.available) : '—'}</dd>
            <dt>Presupuesto</dt><dd>{status ? gib(status.budget) : '—'}</dd><dt>Hilos de CPU</dt><dd>{status?.threads ?? '—'}</dd>
            <dt>Render</dt><dd>{fps ?? 'Sin muestra de interacción'} {fps ? 'FPS' : ''}</dd><dt>Captura estimada</dt><dd>{meta ? gib(meta.estimate_bytes) : '—'}</dd>
            <dt>Rendimiento de generación</dt><dd>{done?.elapsed_ms ? `${(done.steps*1000/done.elapsed_ms).toFixed(2)} tokens/s` : '—'}</dd>
          </dl><h3>Capacidades del backend</h3>{Object.entries(arch?.capabilities ?? {}).map(([k,v]) => <div key={k}><Badge type={v?'REAL':'UNAVAILABLE'}/> <code>{k}</code></div>)}
          <dl>{Object.entries(backends).map(([name,backend]) => <div className="contents" key={name}><dt>{name}</dt>
            <dd>{backend.status === 'active' ? 'Activo' : backend.installed ? 'Runtime detectado · pendiente de validación' : 'UNAVAILABLE'}</dd></div>)}
            <dt>WebGPU</dt><dd>{'gpu' in navigator ? 'API del navegador detectada' : 'UNAVAILABLE'}</dd></dl>
          <p>PyTorch CPU ejecuta la inferencia. WebGL2 renderiza la escena cuando está disponible.</p></div>}
          {view === 'Ajustes' && <div className="content stack"><Badge type="CONCEPTUAL"/>
            <details open><summary>Guía de conceptos</summary>
            <p>Prefill (procesa la pregunta inicial) · Decode (genera los siguientes fragmentos) · KV cache (reutiliza claves y valores anteriores).</p>
            <p>REAL (lectura directa) · DERIVED (cálculo sobre una lectura) · CONCEPTUAL (esquema explicativo) · UNAVAILABLE (sin datos).</p>
            <p>LoRA (aprende un ajuste pequeño sobre los pesos base). AdamW (usa los gradientes para calcular las actualizaciones). Retropropagación (calcula cómo influye cada parámetro en la pérdida).</p>
          </details>
            <label><input type="checkbox" checked={education} onChange={e => setEducation(e.target.checked)}/> Modo educativo</label>
            <label><input type="checkbox" checked={edges} onChange={e => setEdges(e.target.checked)}/> Conexiones de la vista global</label>
            <label>Límite de conexiones <select value={edgeLimit} onChange={e=>setEdgeLimit(Number(e.target.value))}>
              {[8,16,32,64,128].map(n=><option key={n}>{n}</option>)}</select></label>
            <label>Límite de puntos <select value={limit} onChange={e => setLimit(Number(e.target.value))}>{[256,1024,4096].map(n => <option key={n}>{n}</option>)}</select></label>
            <h3>Componentes del bloque</h3>{['attn','mlp','norm'].map(n => <label key={n}><input type="checkbox" checked={!hidden.includes(n)}
              onChange={() => setHidden(hidden.includes(n)?hidden.filter(x=>x!==n):[...hidden,n])}/>{n}</label>)}
          </div>}
        </Panel>
        {inspector}
      </div>
      <Timeline meta={meta} frames={frames} done={done} frame={frame} cursor={cursor} eventIndex={eventIndex} setEventIndex={setEvent}
        cursorTo={cursorTo} playing={playing} setPlaying={setPlaying} run={run}
        stop={() => {if (meta) action(() => api('/runs/' + meta.id + '/stop','POST'));}} active={active} error={error}
        mode={mode} layer={selection.layer} selectLayer={layer => {if (arch) pickModule(arch.blocks[layer], 1);}}/>
    </main>
  </div>;
}

createRoot(document.getElementById('root')!).render(<App/>);
