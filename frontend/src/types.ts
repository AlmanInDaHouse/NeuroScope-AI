export type Tensor = {
  id: string; module: string; shape: number[]; dtype: string; device: string;
  elements: number; bytes: number; aliases: string[]; kind: string;
};
export type Architecture = {
  key: string; revision: string | null; family: string; dtype: string; class: string;
  source_dtype: string[]; estimated_load_bytes: number; bytes: number; elements: number;
  hidden: number; activation: string; heads: number; head_dim: number; kv_heads: number; blocks: string[];
  embedding: string; norm: string; output: string; attention: string; mlp: string;
  modules: Record<string, {type: string; bias: boolean | null}>;
  tensors: Record<string, Tensor>; capabilities: Record<string, boolean>;
};
export type Status = {model: string | null; dtype: string | null; rss: number; available: number;
  total: number; budget: number; busy: boolean; threads: number; run: string | null};
export type Grid = {
  rows: number[]; cols: number[]; values: (number|string)[][]; represented: number;
  total: number; method: string; provenance?: string;
};
export type Activation = {name: string; shape: number[]; l2: number|string; mean: number|string;
  max_abs: number|string; stored: boolean; scope?: 'last_token' | 'full'};
export type Prediction = {id: number; text: string; logit: number; p: number};
export type Distribution = {top: Prediction[]; entropy: number; margin: number;
  selected?: {id: number; rank: number; p: number; logit: number}};
export type Frame = {step: number; phase: string; position: number; kv_tokens: number;
  token: number; piece: string; display_piece?: string; text: string; elapsed_ms: number; events: Activation[];
  distribution: Distribution; positions: number[]; forward_ids: number[]};
export type Meta = {id: string; created: string; request: {prompt: string; profile: string; layer: number};
  model: string; pieces: string[]; display_pieces?: string[]; input_ids: number[]; heads: number; kv_heads: number;
  blocks: string[]; estimate_bytes: number};
export type Done = {status: string; steps: number; elapsed_ms?: number; text?: string; error?: string};
export type ModelList = {local: {key: string; model: string; revision: string|null}[];
  curated: string[]; download: {status?: string; file?: string; received?: number; total?: number; error?: string}};
export const gib = (n: number) => `${(n / 2**30).toFixed(2)} GiB`;
export const concise = (n: number|string) => typeof n === 'number' ? n.toPrecision(5) : n;

export async function api<T>(url: string, method = 'GET', body?: unknown): Promise<T> {
  const res = await fetch('/api' + url, {
    method, headers: body === undefined ? undefined : {'Content-Type': 'application/json'},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail ?? data));
  }
  return data as T;
}
