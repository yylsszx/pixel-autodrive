// 前馈网络：主车策略 MLP（前向 / 反向 / Adam / 序列化 / 参数向量）与城市生成 CPPN。

import { Rng } from './rng.ts';

export type HiddenAct = 'tanh' | 'relu';
export type OutAct = 'tanh' | 'linear' | 'sigmoid';

function actFn(a: OutAct | HiddenAct, z: number): number {
  switch (a) {
    case 'tanh': return Math.tanh(z);
    case 'relu': return z > 0 ? z : 0;
    case 'sigmoid': return 1 / (1 + Math.exp(-z));
    default: return z;
  }
}

/** 按激活类型求导（输入为激活值 y，而不是 z） */
function actDy(a: HiddenAct, y: number): number {
  if (a === 'tanh') return 1 - y * y;
  return y > 0 ? 1 : 0;
}

export interface ForwardCache {
  /** 每层的激活值，a[0] 为输入 */
  a: Float32Array[];
}

export class Mlp {
  readonly sizes: number[];
  readonly hidden: HiddenAct;
  readonly out: OutAct;
  readonly W: Float32Array[];
  readonly b: Float32Array[];
  /** 每层参数偏移（在参数向量中的起始位置），便于 ES 直接读取 */
  readonly offsets: number[] = [];

  constructor(sizes: number[], hidden: HiddenAct = 'tanh', out: OutAct = 'tanh') {
    this.sizes = sizes.slice();
    this.hidden = hidden;
    this.out = out;
    this.W = [];
    this.b = [];
    let off = 0;
    for (let l = 0; l < sizes.length - 1; l++) {
      this.offsets.push(off);
      this.W.push(new Float32Array(sizes[l + 1] * sizes[l]));
      this.b.push(new Float32Array(sizes[l + 1]));
      off += sizes[l + 1] * sizes[l] + sizes[l + 1];
    }
  }

  static random(sizes: number[], rng: Rng, hidden: HiddenAct = 'tanh', out: OutAct = 'tanh'): Mlp {
    const m = new Mlp(sizes, hidden, out);
    for (let l = 0; l < m.W.length; l++) {
      const nIn = sizes[l];
      const std = hidden === 'relu' ? Math.sqrt(2 / nIn) : Math.sqrt(1 / nIn);
      const w = m.W[l];
      for (let i = 0; i < w.length; i++) w[i] = rng.gaussian() * std;
      // 输出层小初始化，让初始策略接近“零动作”
      const scale = l === m.W.length - 1 ? 0.1 : 1;
      if (scale !== 1) for (let i = 0; i < w.length; i++) w[i] *= scale;
    }
    return m;
  }

  get numParams(): number {
    let n = 0;
    for (let l = 0; l < this.W.length; l++) n += this.W[l].length + this.b[l].length;
    return n;
  }

  forward(x: ArrayLike<number>, out?: Float32Array, cache?: ForwardCache): Float32Array {
    let a = x as ArrayLike<number>;
    let own: Float32Array[] | null = null;
    if (cache) {
      own = [Float32Array.from(x)];
      cache.a = own;
    }
    const L = this.W.length;
    for (let l = 0; l < L; l++) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const w = this.W[l];
      const b = this.b[l];
      const o = l === L - 1 ? (out ?? new Float32Array(nOut)) : new Float32Array(nOut);
      const isOut = l === L - 1;
      for (let j = 0; j < nOut; j++) {
        let s = b[j];
        const row = j * nIn;
        for (let i = 0; i < nIn; i++) s += w[row + i] * a[i];
        o[j] = actFn(isOut ? this.out : this.hidden, s);
      }
      a = o;
      if (cache && own) own.push(o);
    }
    return a as Float32Array;
  }

  /** 反向传播：给定输出层误差 dL/dy，累加梯度到 gW / gb（调用方负责清零） */
  backward(cache: ForwardCache, dout: ArrayLike<number>, gW: Float32Array[], gb: Float32Array[]): void {
    const L = this.W.length;
    const acts = cache.a;
    let delta = Float32Array.from(dout);
    for (let l = L - 1; l >= 0; l--) {
      const nIn = this.sizes[l];
      const nOut = this.sizes[l + 1];
      const aPrev = acts[l];
      const w = this.W[l];
      const gw = gW[l];
      const gbl = gb[l];
      const y = acts[l + 1];
      const d = new Float32Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let dy = delta[j];
        if (l === L - 1) {
          if (this.out === 'tanh') dy *= 1 - y[j] * y[j];
          else if (this.out === 'sigmoid') dy *= y[j] * (1 - y[j]);
        } else {
          dy *= actDy(this.hidden, y[j]);
        }
        d[j] = dy;
        gbl[j] += dy;
        const row = j * nIn;
        for (let i = 0; i < nIn; i++) gw[row + i] += dy * aPrev[i];
      }
      if (l > 0) {
        const nd = new Float32Array(nIn);
        for (let i = 0; i < nIn; i++) {
          let s = 0;
          for (let j = 0; j < nOut; j++) s += w[j * nIn + i] * d[j];
          nd[i] = s;
        }
        delta = nd;
      }
    }
  }

  /** 参数打包成一维向量（ES 的训练向量） */
  toVector(out?: Float64Array): Float64Array {
    const n = this.numParams;
    const v = out && out.length === n ? out : new Float64Array(n);
    let k = 0;
    for (let l = 0; l < this.W.length; l++) {
      v.set(this.W[l], k);
      k += this.W[l].length;
      v.set(this.b[l], k);
      k += this.b[l].length;
    }
    return v;
  }

  loadVector(v: ArrayLike<number>): void {
    let k = 0;
    for (let l = 0; l < this.W.length; l++) {
      for (let i = 0; i < this.W[l].length; i++) this.W[l][i] = v[k + i];
      k += this.W[l].length;
      for (let i = 0; i < this.b[l].length; i++) this.b[l][i] = v[k + i];
      k += this.b[l].length;
    }
  }

  copyFrom(other: Mlp): void {
    for (let l = 0; l < this.W.length; l++) {
      this.W[l].set(other.W[l]);
      this.b[l].set(other.b[l]);
    }
  }

  clone(): Mlp {
    const m = new Mlp(this.sizes, this.hidden, this.out);
    m.copyFrom(this);
    return m;
  }

  toPlain(): { sizes: number[]; hidden: string; out: string; w: number[][]; b: number[][] } {
    return {
      sizes: this.sizes.slice(),
      hidden: this.hidden,
      out: this.out,
      w: this.W.map((a) => Array.from(a)),
      b: this.b.map((a) => Array.from(a)),
    };
  }

  static fromPlain(p: { sizes: number[]; hidden: string; out: string; w: number[][]; b: number[][] }): Mlp {
    const m = new Mlp(p.sizes, p.hidden as HiddenAct, p.out as OutAct);
    for (let l = 0; l < m.W.length; l++) {
      m.W[l].set(p.w[l]);
      m.b[l].set(p.b[l]);
    }
    return m;
  }
}

export class Adam {
  readonly mW: Float32Array[];
  readonly vW: Float32Array[];
  readonly mb: Float32Array[];
  readonly vb: Float32Array[];
  lr: number;
  readonly beta1 = 0.9;
  readonly beta2 = 0.999;
  readonly eps = 1e-8;
  t = 0;

  constructor(net: Mlp, lr = 1e-3) {
    this.lr = lr;
    this.mW = net.W.map((w) => new Float32Array(w.length));
    this.vW = net.W.map((w) => new Float32Array(w.length));
    this.mb = net.b.map((b) => new Float32Array(b.length));
    this.vb = net.b.map((b) => new Float32Array(b.length));
  }

  step(net: Mlp, gW: Float32Array[], gb: Float32Array[], scale = 1): void {
    this.t++;
    const c1 = 1 - Math.pow(this.beta1, this.t);
    const c2 = 1 - Math.pow(this.beta2, this.t);
    for (let l = 0; l < net.W.length; l++) {
      const upd = (p: Float32Array, g: Float32Array, m: Float32Array, v: Float32Array): void => {
        for (let i = 0; i < p.length; i++) {
          const gi = g[i] / scale;
          m[i] = this.beta1 * m[i] + (1 - this.beta1) * gi;
          v[i] = this.beta2 * v[i] + (1 - this.beta2) * gi * gi;
          p[i] -= this.lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + this.eps);
        }
      };
      upd(net.W[l], gW[l], this.mW[l], this.vW[l]);
      upd(net.b[l], gb[l], this.mb[l], this.vb[l]);
    }
  }
}

// ---------------------------------------------------------------------------
// CPPN：输入坐标 → 混合激活隐层 → 多输出场。用于“神经网络实时涌现”道路街区。
// ---------------------------------------------------------------------------

export type CppnAct = 'sin' | 'cos' | 'gauss' | 'tanh' | 'softsign' | 'abs' | 'quad';

function cppnAct(a: CppnAct, z: number): number {
  switch (a) {
    case 'sin': return Math.sin(z);
    case 'cos': return Math.cos(z);
    case 'gauss': return Math.exp(-z * z * 0.5) * 2 - 1;
    case 'tanh': return Math.tanh(z);
    case 'softsign': return z / (1 + Math.abs(z));
    case 'abs': return Math.abs(z) * 2 - 1;
    default: return z * z * 0.5 - 0.5;
  }
}

export class Cppn {
  readonly nIn: number;
  readonly nHidden: number;
  readonly nOut: number;
  readonly W1: Float32Array;
  readonly b1: Float32Array;
  readonly acts: CppnAct[];
  readonly W2: Float32Array;
  readonly b2: Float32Array;
  private hiddenBuf: Float32Array;

  constructor(nIn: number, nHidden: number, nOut: number, rng: Rng) {
    this.nIn = nIn;
    this.nHidden = nHidden;
    this.nOut = nOut;
    const pool: CppnAct[] = ['sin', 'gauss', 'tanh', 'sin', 'softsign', 'cos', 'gauss', 'abs'];
    this.acts = [];
    for (let i = 0; i < nHidden; i++) this.acts.push(pool[rng.int(pool.length)]);
    this.W1 = new Float32Array(nHidden * nIn);
    this.b1 = new Float32Array(nHidden);
    this.W2 = new Float32Array(nOut * nHidden);
    this.b2 = new Float32Array(nOut);
    const s1 = Math.sqrt(2.2 / nIn) * 2.0;
    const s2 = Math.sqrt(1 / nHidden);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = rng.gaussian() * s1;
    for (let i = 0; i < this.b1.length; i++) this.b1[i] = rng.gaussian() * 1.0;
    for (let i = 0; i < this.W2.length; i++) this.W2[i] = rng.gaussian() * s2;
    this.hiddenBuf = new Float32Array(nHidden);
  }

  forward(x: ArrayLike<number>, out: Float32Array): Float32Array {
    const h = this.hiddenBuf;
    for (let j = 0; j < this.nHidden; j++) {
      let s = this.b1[j];
      const row = j * this.nIn;
      for (let i = 0; i < this.nIn; i++) s += this.W1[row + i] * x[i];
      h[j] = cppnAct(this.acts[j], s);
    }
    for (let k = 0; k < this.nOut; k++) {
      let s = this.b2[k];
      const row = k * this.nHidden;
      for (let j = 0; j < this.nHidden; j++) s += this.W2[row + j] * h[j];
      out[k] = s;
    }
    return out;
  }
}
