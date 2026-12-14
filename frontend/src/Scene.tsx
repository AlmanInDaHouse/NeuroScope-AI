import {Component, useEffect, useLayoutEffect, useMemo, useRef, useState} from 'react';
import type {ReactNode} from 'react';
import {Canvas, useFrame, useThree} from '@react-three/fiber';
import {OrbitControls, OrthographicCamera, PerspectiveCamera, Html, PerformanceMonitor} from '@react-three/drei';
import * as THREE from 'three';
import type {Architecture, Frame, Grid} from './types';

export type Node = {id: string; label: string; position: [number, number, number];
  size: [number, number, number]; color: string};
export type SceneProps = {nodes: Node[]; matrix: Grid|null; selected: string; onSelect: (id: string) => void;
  onCell: (r: number, c: number, value: number|string) => void; flat: boolean;
  orthographic: boolean; revision: number; connections: number; onFps: (value: number) => void};

export function makeNodes(a: Architecture | null, level: number, layer: number, frame: Frame | undefined,
                          event: string, hidden: string[]): Node[] {
  if (!a) return [];
  if (level === 0) {
    const count = a.blocks.length + 2;
    const labels = [['embedding', a.embedding], ...a.blocks.map((id, i) => [`L${i}`, id]), ['norm_final', a.norm], ['lm_head', a.output]];
    const maximum = Math.max(1, ...((frame?.events ?? []).filter(e => e.name.endsWith('.residual'))
      .map(e => typeof e.l2 === 'number' ? e.l2 : 0)));
    return labels.map(([label, id], i) => {
      const step = frame?.events.find(e => e.name === (label.startsWith('L') ? `${label}.residual` : label));
      const lit = step && (step.name === event);
      const ratio = step && typeof step.l2 === 'number' ? Math.min(1, step.l2 / maximum) : 0;
      const base = id === a.embedding || id === a.output || id === a.norm ? '#36a8e7' : '#4976a3';
      return {id, label: id === a.embedding ? 'Embeddings' : id === a.norm ? 'Norm' : id === a.output ? 'LM Head' : label,
        position: [0, (count / 2 - i) * .34, 0],
        size: [3.7, .18, 1.65],
        color: lit ? '#d2fbff' : ratio ? new THREE.Color('#30475f').lerp(new THREE.Color('#1ed7fa'), ratio).getStyle() : base};
    });
  }
  const path = a.blocks[layer];
  if (!path) return [];
  const components = Object.keys(a.modules).filter(id => id.startsWith(path + '.') && id.split('.').length <= path.split('.').length + 2);
  return components.filter(id => !hidden.some(entry => id.includes(entry))).map((id, i, all) => {
    const suffix = id.slice(path.length + 1);
    return {id, label: suffix.replace('self_attn.', ''), position: [(i % 3 - 1) * 2.45, (Math.ceil(all.length / 3) / 2 - Math.floor(i / 3)) * .7, 0],
      size: [2.05, .34, .82], color: suffix.includes(a.attention) ? '#aa8cff' : suffix.includes('norm') ? '#60bdeb' : '#3b9eb6'};
  });
}

function Objects({nodes, selected, onSelect}: Pick<SceneProps, 'nodes'|'selected'|'onSelect'>) {
  const mesh = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree(s => s.invalidate);
  useLayoutEffect(() => {
    const target = mesh.current;
    if (!target) return;
    const object = new THREE.Object3D();
    nodes.forEach((node, i) => {
      object.position.set(...node.position);
      object.scale.set(...node.size);
      object.updateMatrix();
      target.setMatrixAt(i, object.matrix);
      target.setColorAt(i, new THREE.Color(node.id === selected ? '#b7f7ff' : node.color));
    });
    target.instanceMatrix.needsUpdate = true;
    if (target.instanceColor) target.instanceColor.needsUpdate = true;
    target.computeBoundingSphere();
    invalidate();
  }, [nodes, selected, invalidate]);
  if (!nodes.length) return null;
  return <instancedMesh key={nodes.length} ref={mesh} args={[undefined, undefined, nodes.length]}
    onClick={e => {e.stopPropagation(); if (e.instanceId !== undefined) onSelect(nodes[e.instanceId].id);}}
    onPointerOver={e => {e.stopPropagation(); document.body.style.cursor = 'pointer';}}
    onPointerOut={() => {document.body.style.cursor = '';}}>
    <boxGeometry args={[1, 1, 1]}/>
    <meshStandardMaterial roughness={.75} metalness={.12}/>
  </instancedMesh>;
}

function Connections({nodes, limit}: {nodes: Node[]; limit: number}) {
  const positions = useMemo(() => new Float32Array(nodes.slice(0, Math.min(nodes.length - 1, limit)).flatMap((node, i) =>
    [...node.position, ...nodes[i + 1].position])), [nodes, limit]);
  return <lineSegments><bufferGeometry><bufferAttribute attach="attributes-position" args={[positions, 3]}/></bufferGeometry>
    <lineBasicMaterial color="#5e81aa" opacity={.55} transparent/></lineSegments>;
}

export function cellColor(value: number|string, max: number) {
  if (typeof value !== 'number') return '#e55669';
  const ratio = max > 0 ? Math.min(1, Math.abs(value) / max) : 0;
  if (ratio < .005) return '#39495b';
  return new THREE.Color('#263447').lerp(new THREE.Color(value < 0 ? '#3d8cff' : '#4fe0a0'), Math.sqrt(ratio)).getStyle();
}

function Matrix({matrix, onCell}: {matrix: Grid; onCell: SceneProps['onCell']}) {
  const points = useRef<THREE.InstancedMesh>(null);
  const invalidate = useThree(s => s.invalidate);
  const max = useMemo(() => matrix.values.flat().reduce<number>((acc, v) => Math.max(acc, typeof v === 'number' ? Math.abs(v) : 0), 0), [matrix]);
  useLayoutEffect(() => {
    const mesh = points.current;
    if (!mesh) return;
    const object = new THREE.Object3D();
    const dx = 7 / matrix.cols.length;
    const dy = 6 / matrix.rows.length;
    for (const [r, row] of matrix.values.entries()) for (const [c, value] of row.entries()) {
      const n = r * matrix.cols.length + c;
      object.position.set((c + .5) * dx - 3.5, 3 - (r + .5) * dy, 0);
      object.scale.set(dx * .96, dy * .96, .08);
      object.updateMatrix();
      mesh.setMatrixAt(n, object.matrix);
      mesh.setColorAt(n, new THREE.Color(cellColor(value, max)));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
    invalidate();
  }, [matrix, max, invalidate]);
  return <instancedMesh ref={points} args={[undefined, undefined, matrix.represented]} onClick={e => {
    if (e.instanceId === undefined) return;
    const r = Math.floor(e.instanceId / matrix.cols.length);
    const c = e.instanceId % matrix.cols.length;
    onCell(matrix.rows[r], matrix.cols[c], matrix.values[r][c]);
  }}><boxGeometry/><meshBasicMaterial/></instancedMesh>;
}

function SampleFps({onFps}: {onFps: SceneProps['onFps']}) {
  const sample = useRef({frames: 0, start: 0, last: 0});
  useFrame(() => {
    const now = performance.now(), s = sample.current;
    if (!s.start || now - s.last > 200) {s.start = now; s.frames = 0;}
    s.frames += 1;
    s.last = now;
    if (now - s.start >= 650) {
      onFps(Math.round((s.frames - 1) * 1000 / (now - s.start)));
      s.start = now; s.frames = 1;
    }
  });
  return null;
}

class SceneError extends Component<{children: ReactNode; fallback: ReactNode}, {failed: boolean}> {
  state = {failed: false};
  static getDerivedStateFromError() {return {failed: true};}
  render() {return this.state.failed ? this.props.fallback : this.props.children;}
}

export function Heatmap({matrix, onCell}: {matrix: Grid; onCell: SceneProps['onCell']}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const max = useMemo(() => matrix.values.flat().reduce<number>((n, v) => typeof v === 'number' ? Math.max(n, Math.abs(v)) : n, 0), [matrix]);
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    const dx = 640 / matrix.cols.length, dy = 280 / matrix.rows.length;
    matrix.values.forEach((row, r) => row.forEach((v, c) => {
      ctx.fillStyle = cellColor(v, max);
      ctx.fillRect(Math.floor(c * dx), Math.floor(r * dy), Math.ceil(dx), Math.ceil(dy));
    }));
  }, [matrix, max]);
  return <div><canvas className="heatmap" aria-label="Mapa de calor de datos reales" ref={canvas} width={640} height={280}
    onClick={e => {
      const rect = e.currentTarget.getBoundingClientRect();
      const r = Math.min(matrix.rows.length - 1, Math.floor((e.clientY - rect.top) / rect.height * matrix.rows.length));
      const c = Math.min(matrix.cols.length - 1, Math.floor((e.clientX - rect.left) / rect.width * matrix.cols.length));
      onCell(matrix.rows[r], matrix.cols[c], matrix.values[r][c]);
    }}/><small>−{max.toPrecision(3)} azul · 0 gris · +{max.toPrecision(3)} verde</small></div>;
}

export function Scene(props: SceneProps) {
  const {nodes, matrix, flat, selected, onSelect, onCell, orthographic, revision, connections, onFps} = props;
  const [dpr, setDpr] = useState(1);
  const [hover, setHover] = useState('');
  const webgl = useMemo(() => {
    const context = document.createElement('canvas').getContext('webgl2');
    if (!context) return false;
    context.getExtension('WEBGL_lose_context')?.loseContext();
    return true;
  }, []);
  const alternative = matrix ? <Heatmap matrix={matrix} onCell={onCell}/> :
    <div className="diagram">{nodes.map(n => <button key={n.id} style={{borderColor: n.color}}
      className={n.id === selected ? 'active' : ''} onClick={() => onSelect(n.id)}>{n.label}</button>)}</div>;
  if (flat || !webgl) return alternative;
  return <SceneError fallback={alternative}><div className="canvas-wrap" onPointerLeave={() => setHover('')}>
    <Canvas frameloop="demand" dpr={dpr} onCreated={({gl}) => {
      const context = gl.getContext();
      const debug = context.getExtension('WEBGL_debug_renderer_info');
      const painter = debug ? context.getParameter(debug.UNMASKED_RENDERER_WEBGL) : context.getParameter(context.RENDERER);
      gl.domElement.dataset.renderer = String(painter);
    }}>
      <color attach="background" args={['#080f1c']}/>
      {orthographic ? <OrthographicCamera key={revision} makeDefault position={[9, 8, 15]} zoom={43}/>
        : <PerspectiveCamera key={revision} makeDefault position={[9, 8, 15]} fov={43}/>}
      <OrbitControls key={revision} makeDefault enableDamping dampingFactor={.15}/>
      <ambientLight intensity={1.6}/><directionalLight position={[5, 12, 8]} intensity={2}/>
      <gridHelper args={[35, 35, '#263a52', '#172435']} position={[0, -5.2, 0]}/>
      <SampleFps onFps={onFps}/>
      <PerformanceMonitor onDecline={() => setDpr(.72)} onIncline={() => setDpr(1)}/>
      {matrix ? <Matrix key={matrix.represented} matrix={matrix} onCell={onCell}/> : <>
        <Objects nodes={nodes} selected={selected} onSelect={onSelect}/>
        {connections > 0 && <Connections nodes={nodes} limit={connections}/>}
        {nodes.filter((_, i) => nodes.length < 20 || i % 4 === 0 || nodes[i].id === selected || i === nodes.length - 1)
          .map(n => <Html key={n.id} position={[n.position[0] + n.size[0] / 2 + .12, n.position[1], .75]}>
            <button type="button" className="scene-label" style={{color: n.id === selected ? '#c1f6ff' : '#8eabc8'}}
              onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover('')}
              onClick={() => onSelect(n.id)}>{n.label}</button>
          </Html>)}
      </>}
    </Canvas>
    {hover && <small className="hover-label">{hover}</small>}
  </div></SceneError>;
}
