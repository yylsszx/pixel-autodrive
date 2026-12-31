// 行为克隆：用脚本教师的 (观测 → 动作) 样本监督训练策略网络（Adam + 小批量的 MSE），带 10% 验证集与输入噪声增广。
import { Mlp, Adam } from '../engine/nn.ts';
import type { Rng } from '../engine/rng.ts';
import { OBS_DIM } from '../engine/sensors.ts';
import type { Sample } from './rollout.ts';

export interface BCOptions {
  epochs?: number;
  lr?: number;
  batchSize?: number;
  noise?: number;
  onEpoch?: (epoch: number, trainLoss: number, valLoss: number) => void;
}

export interface BCResult {
  trainLoss: number;
  valLoss: number;
  history: { train: number; val: number }[];
  samples: number;
}

export function trainBC(samples: Sample[], net: Mlp, rng: Rng, opts: BCOptions = {}): BCResult {
  const epochs = opts.epochs ?? 20;
  const lr = opts.lr ?? 3e-3;
  const batchSize = opts.batchSize ?? 64;
  const noise = opts.noise ?? 0.02;
  const n = samples.length;
  if (n < 10) return { trainLoss: 0, valLoss: 0, history: [], samples: n };
  // 打乱并划分验证集
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = rng.int(i + 1); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
  const nVal = Math.max(1, Math.floor(n * 0.1));
  const valIdx = idx.slice(0, nVal); const trainIdx = idx.slice(nVal);
  const opt = new Adam(net, lr);
  const x = new Float32Array(OBS_DIM);
  const history: { train: number; val: number }[] = [];
  let trainLoss = 0; let valLoss = 0;
  for (let ep = 0; ep < epochs; ep++) {
    trainLoss = 0;
    for (let i = trainIdx.length - 1; i > 0; i--) { const j = rng.int(i + 1); const t = trainIdx[i]; trainIdx[i] = trainIdx[j]; trainIdx[j] = t; }
    const gW = net.W.map((w) => new Float32Array(w.length));
    const gb = net.b.map((b) => new Float32Array(b.length));
    let inBatch = 0;
    for (let k = 0; k < trainIdx.length; k++) {
      const s = samples[trainIdx[k]];
      for (let d = 0; d < OBS_DIM; d++) x[d] = s.obs[d] + (noise > 0 ? rng.gaussian() * noise : 0);
      const cache = { a: [] as Float32Array[] };
      const out = net.forward(x, undefined, cache);
      const e0 = out[0] - s.act[0]; const e1 = out[1] - s.act[1];
      trainLoss += e0 * e0 + e1 * e1;
      net.backward(cache, [2 * e0, 2 * e1], gW, gb);
      inBatch++;
      if (inBatch === batchSize || k === trainIdx.length - 1) {
        opt.step(net, gW, gb, inBatch);
        for (const w of gW) w.fill(0); for (const b of gb) b.fill(0);
        inBatch = 0;
      }
    }
    trainLoss /= trainIdx.length;
    valLoss = 0;
    for (const vi of valIdx) {
      const s = samples[vi];
      const out = net.forward(s.obs);
      valLoss += (out[0] - s.act[0]) ** 2 + (out[1] - s.act[1]) ** 2;
    }
    valLoss /= valIdx.length;
    history.push({ train: trainLoss, val: valLoss });
    if (opts.onEpoch) opts.onEpoch(ep, trainLoss, valLoss);
  }
  return { trainLoss, valLoss, history, samples: n };
}
