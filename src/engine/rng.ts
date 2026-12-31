// 确定性随机数：SplitMix32 播种 → xoshiro128** 序列。
// 整个引擎禁止使用 Math.random()，保证同一种子在同一运行时内逐步可复现。

function rotl(x: number, k: number): number {
  return ((x << k) | (x >>> (32 - k))) >>> 0;
}

export class Rng {
  private s0 = 0;
  private s1 = 0;
  private s2 = 0;
  private s3 = 0;
  private gaussCache: number | null = null;

  constructor(seed: number) {
    let sm = seed >>> 0;
    const next = (): number => {
      sm = (sm + 0x9e3779b9) >>> 0;
      let z = sm;
      z = Math.imul(z ^ (z >>> 16), 0x21f0aaad) >>> 0;
      z = Math.imul(z ^ (z >>> 15), 0x735a2d97) >>> 0;
      return (z ^ (z >>> 15)) >>> 0;
    };
    this.s0 = next();
    this.s1 = next();
    this.s2 = next();
    this.s3 = next();
    if ((this.s0 | this.s1 | this.s2 | this.s3) === 0) this.s0 = 1;
  }

  /** [0, 2^32) 的无符号整数 */
  nextU32(): number {
    const result = Math.imul(rotl(Math.imul(this.s1, 5) >>> 0, 7), 9) >>> 0;
    const t = (this.s1 << 9) >>> 0;
    this.s2 ^= this.s0;
    this.s3 ^= this.s1;
    this.s1 ^= this.s2;
    this.s0 ^= this.s3;
    this.s2 ^= t;
    this.s3 = rotl(this.s3, 11);
    this.s0 >>>= 0;
    this.s1 >>>= 0;
    this.s2 >>>= 0;
    this.s3 >>>= 0;
    return result;
  }

  /** [0, 1) */
  next(): number {
    return this.nextU32() / 4294967296;
  }

  range(a: number, b: number): number {
    return a + (b - a) * this.next();
  }

  /** [0, n) 整数 */
  int(n: number): number {
    return Math.floor(this.next() * n);
  }

  pick<T>(arr: readonly T[]): T {
    return arr[this.int(arr.length)];
  }

  chance(p: number): boolean {
    return this.next() < p;
  }

  /** 标准正态（Box–Muller，缓存第二个值） */
  gaussian(): number {
    if (this.gaussCache !== null) {
      const v = this.gaussCache;
      this.gaussCache = null;
      return v;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = this.next();
    v = this.next();
    const r = Math.sqrt(-2 * Math.log(u));
    const th = 2 * Math.PI * v;
    this.gaussCache = r * Math.sin(th);
    return r * Math.cos(th);
  }
}

/** 把若干整数混合成一个 32 位哈希（用于无状态的 id / 抖动） */
export function hash32(...vals: number[]): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < vals.length; i++) {
    let x = Math.floor(vals[i]) | 0;
    h ^= x;
    h = Math.imul(h, 0x01000193) >>> 0;
    x ^= x >>> 16;
    h = Math.imul(h ^ x, 0x85ebca6b) >>> 0;
    h = (h ^ (h >>> 13)) >>> 0;
    h = Math.imul(h, 0xc2b2ae35) >>> 0;
    h = (h ^ (h >>> 16)) >>> 0;
  }
  return h >>> 0;
}

/** hash32 → [0,1) */
export function hash01(...vals: number[]): number {
  return hash32(...vals) / 4294967296;
}
