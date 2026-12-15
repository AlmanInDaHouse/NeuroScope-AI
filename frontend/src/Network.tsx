import {useState} from 'react';
import {concise, type Architecture, type Frame} from './types';

export type Layout = 'Circuito'|'Órbita'|'Historial';
export const layouts:Layout[] = ['Circuito','Órbita','Historial'];

export function Network({layout, values, active, selected, pick, label, history, cursor, move}:{
  layout:Layout; values:(number|null)[]; active:number; selected:number; pick:(layer:number)=>void;
  label:string; history?:(number|null)[][];cursor?:number;move?:(t:number)=>void
}) {
  const count=values.length;
  const max=Math.max(0,...(layout==='Historial'&&history ? history.flat() : values).map(x=>x??0));
  const strength=(v:number|null)=>max && v!==null ? Math.sqrt(v/max) : 0;
  const color=(i:number)=>i>=active?'#ffb568':'#54dace';
  const w=648/count;
  const rows=history?.length??0;
  const ring=layout==='Órbita';
  return <div className="network">
    <svg viewBox="0 0 720 312" role="group" aria-label={layout+' por bloque'}>
      {layout==='Circuito' && <g aria-hidden="true">
        {[0,1,2,3,4,5,6].map(k=><path key={k} d={`M18 146 Q34 146 48 ${56+k*30} H672 Q686 ${56+k*30} 702 146`} fill="none" stroke="#28566c"/>)}
        {[18,702].map(x=><circle key={x} cx={x} cy="146" r="5" fill="#e0f7ff"/>)}
        <text x="36" y="24">Entrada</text><text x="684" textAnchor="end" y="24">Salida</text>
      </g>}
      {ring&&<g transform="translate(360 153)" textAnchor="middle">
        {[82,114,136].map(r=><circle key={r} r={r} stroke="#244157" strokeDasharray="2 5" fill="none"/>)}
        <text y="-15">Bloque {selected}</text>
        <text y="12" style={{fontSize:21,fill:'#fff'}}>{values[selected]!=null?concise(values[selected]!):'—'}</text>
        <text y="33">{label}</text>
      </g>}
      {layout==='Historial' && !rows && <text x="360" y="150" textAnchor="middle">El historial aparecerá con el primer paso.</text>}
      {values.map((v,i)=>{
        const x=36+(i+.5)*w, f=strength(v), c=color(i), focus=selected===i;
        const deg=360*i/count;
        const angle=(deg-90)*Math.PI/180;
        const tag='Bloque '+i+' · '+label+' '+(v===null?'sin captura':concise(v));
        return <g key={i} role="button" aria-label={tag} aria-pressed={focus} tabIndex={0} style={{cursor:'pointer'}}
          onKeyDown={e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick(i)}}}
          onClick={()=>pick(i)}><title>{tag}</title>
          {ring ? <>
            <g transform={`translate(360 153) rotate(${deg})`}>
              <rect x={-Math.min(11,205/count)} y={-94-f*37} width={Math.min(22,410/count)} height={24+f*37} rx="4"
                fill={c} fillOpacity={v===null?.38:.23+.77*f} stroke={focus?'white':c} strokeWidth={focus?2:1}/>
            </g>
            {(count<36||i%4===0||focus)&&<text x={360+144*Math.cos(angle)} y={157+144*Math.sin(angle)} textAnchor="middle">{i}</text>}
          </> : <>
            <rect x={x-w*.44} y="35" height="222" width={w*.88} rx="5" stroke={focus?'#ecfbff':c}
              strokeOpacity={focus?1:.33} fill={c} fillOpacity={focus?.16:.035}/>
            {layout==='Circuito' ? <g>
              <path d={`M${x} 56 v180`} stroke={c} opacity=".35"/>
              {Array.from({length:7},(_,k)=><circle key={k} cx={x} cy={56+30*k} r={Math.min(w*.33,4+4*f)}
                stroke={c} fill={c} fillOpacity={v===null?.22:.1+.9*f}/>)}
            </g>:history?.map((row,t)=><rect key={t} x={x-w*.4} y={38+t*216/rows} width={w*.8}
              height={216/rows} fill={c} opacity={.08+.92*strength(row[i])}
              onClick={()=>move?.(t)}><title>Paso {t+1} · L{i} · {row[i]??'—'}</title></rect>)}
            {(count<=32||i%4===0||focus)&&<text x={x} y="277" textAnchor="middle" style={{fill:focus?'white':c}}>{i}</text>}
          </>}
        </g>})}
      {layout==='Historial' && rows>0 && <g style={{pointerEvents:'none'}}>
        <text x="36" y="23">Pasos 1 → {rows} · de arriba abajo</text>
        <rect x="34" y={38+(cursor??0)*216/rows} width="652" height={216/rows} fill="none" stroke="white"/>
      </g>}
      {!ring && <text x="360" y="304" textAnchor="middle">Bloque</text>}
    </svg>
    <div className="scale"><span className="swatch">Base</span>{active<count&&<span className="swatch hot">Con LoRA</span>}
      <span>{max>0?label+' · intensidad √(valor / '+concise(max)+')':values.some(v=>v!==null)?label+' · todos a cero':'Sin mediciones'}</span>
    </div>
  </div>
}

export function TraceMap({arch,frames,cursor,select,layer,move}:{
  arch:Architecture;frames:Frame[];cursor:number;select:(i:number)=>void;layer:number;move:(i:number)=>void
}){
  const [layout,setLayout]=useState<Layout>('Circuito');
  const history=frames.map(frame=>arch.blocks.map((_,i)=>{
    const l=frame.events.find(e=>e.name==='L'+i+'.residual')?.l2;
    return typeof l==='number'?l:null;
  }));
  const values=history[cursor]??arch.blocks.map(()=>null);
  return <div className="content stack visual-map">
    <div className="controls">{layouts.map(name=><button key={name} aria-pressed={layout===name} className={layout===name?'active':''} onClick={()=>setLayout(name)}>{name}</button>)}</div>
    <Network layout={layout} values={values} active={values.length} selected={layer} pick={select} label="Norma L2" history={history} cursor={cursor} move={move}/>
    <p><b>L{layer}</b> · Norma L2 (tamaño del vector que pasa al siguiente bloque) <b>{values[layer]===null?'sin captura':concise(values[layer])}</b></p>
    <p>Esquema conceptual por bloques. Los puntos representan un bloque en conjunto. La intensidad se calcula con el último token de cada paso.</p>
    {!frames.length&&<p>Ejecuta un prompt abajo o reproduce una traza para ver las activaciones.</p>}
  </div>
}
