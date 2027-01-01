// 全栈（GOD 大网 → PDP）的训练数据打包与监督训练：
//   · GOD：自动标注标签监督（占用 / 红绿灯用 BCE-with-logits，道路结构 / 车流用 MSE），Adam 小批量；
//   · PDP：以训练好的 GOD 的输出为输入，模仿教师的轨迹标签（MSE）。
import { Mlp, Adam } from '../engine/nn.ts';
import type { Rng } from '../engine/rng.ts';
import { GOD_IN, GOD_OUT, GOD_OCC, GOD_CFG, GOD_OFF, GOD_NBIN, GOD_NREG, GOD_HID, godForward, pdpInput, PDP_IN, PDP_OUT, type StackPlain } from '../engine/av/stack.ts';
import type { StackSample } from '../engine/sim.ts';

export interface GodMetrics { iouStatic: number; iouVehicle: number; roadRmse: number; lightAcc: number; stopErr: number; loss: number }

/** 跨线程 / Worker 传输用的平铺打包 */
export interface StackSamplePack { n: number; godIn: Float32Array; godLabel: Float32Array | null; pdpAct: Float32Array; ego: Float32Array; nav: Float32Array; threat: Float32Array }

export function packStackSamples(ss: StackSample[]): StackSamplePack {
  const n = ss.length; let hasLabel = true;
  for (const s of ss) if (!s.godLabel) hasLabel = false;
  const pack: StackSamplePack = { n, godIn: new Float32Array(n * GOD_IN), godLabel: hasLabel ? new Float32Array(n * GOD_OUT) : null, pdpAct: new Float32Array(n * PDP_OUT), ego: new Float32Array(n * 3), nav: new Float32Array(n * 3), threat: new Float32Array(n * 2) };
  ss.forEach((s, i) => {
    pack.godIn.set(s.godIn, i * GOD_IN);
    if (pack.godLabel && s.godLabel) pack.godLabel.set(s.godLabel, i * GOD_OUT);
    pack.pdpAct.set(s.pdpAct, i * PDP_OUT);
    pack.ego.set(s.ego, i * 3); pack.nav.set(s.nav, i * 3); pack.threat.set(s.threat, i * 2);
  });
  return pack;
}

export function unpackStackSamples(p: StackSamplePack): StackSample[] {
  const out: StackSample[] = [];
  for (let i = 0; i < p.n; i++) {
    out.push({ godIn: p.godIn.slice(i * GOD_IN, (i + 1) * GOD_IN), godLabel: p.godLabel ? p.godLabel.slice(i * GOD_OUT, (i + 1) * GOD_OUT) : null, pdpAct: p.pdpAct.slice(i * PDP_OUT, (i + 1) * PDP_OUT), ego: p.ego.slice(i * 3, i * 3 + 3), nav: p.nav.slice(i * 3, i * 3 + 3), threat: p.threat.slice(i * 2, i * 2 + 2) });
  }
  return out;
}

const godOutBuf = new Float32Array(GOD_OUT);
const godHidBuf = new Float32Array(GOD_HID);
const pdpInBuf = new Float32Array(PDP_IN);

/** 用训练好的 GOD 把样本转换成 PDP 的 (输入, 标签) 对 */
export function toPdpSamples(ss: StackSample[], god: Mlp): { pdpIn: Float32Array[]; act: Float32Array[] } {
  const pdpIn: Float32Array[] = []; const act: Float32Array[] = [];
  for (const s of ss) {
    if (!s.godLabel) continue;
    godForward(god, s.godIn, godOutBuf, godHidBuf);
    pdpInput(godOutBuf, godHidBuf, s.ego[0], s.ego[1], s.ego[2], s.nav, s.threat[0], s.threat[1], pdpInBuf);
    pdpIn.push(Float32Array.from(pdpInBuf)); act.push(s.pdpAct);
  }
  return { pdpIn, act };
}

// ---------------------------------------------------------------------------
// GOD 大网监督训练
// ---------------------------------------------------------------------------

const N_BIN = GOD_NBIN;                 // 二分类通道数：占用 ×2 + 车道到头 + 在路口 + 红绿灯 4
const N_REG = GOD_NREG;                 // 回归通道数：道路结构 / 停车线 / 车流

/** 单样本损失与梯度（写入 dout）：返回损失值 */
function godLossGrad(net: Mlp, x: Float32Array, y: Float32Array, cache: { a: Float32Array[] }, dout: Float32Array): number {
  const o = net.forward(x, undefined, cache);
  let loss = 0;
  // 二分类：BCE with logits。车辆占据（稀少，3% 左右）的正样本与红绿灯通道加权
  for (let i = 0; i < N_BIN; i++) {
    const z = o[i];
    const p = 1 / (1 + Math.exp(-z));
    const t = y[i];
    const w = i >= GOD_OFF.occVehicle && i < GOD_OFF.occVehicle + GOD_OCC ? (t > 0.5 ? 3 : 1) : i >= GOD_OFF.light ? 2 : 1;
    loss += w * (-(t * Math.log(p + 1e-9) + (1 - t) * Math.log(1 - p + 1e-9)));
    dout[i] = w * (p - t) / N_BIN;
  }
  // 回归：MSE。停车线距离加权（PDP 据此做路口减速与停车）
  for (let i = N_BIN; i < GOD_OUT; i++) {
    const e = o[i] - y[i];
    const w = i === GOD_OFF.stopLine ? 4 : 1;
    loss += w * e * e;
    dout[i] = w * 2 * e / N_REG;
  }
  return loss;
}

export function evalGod(samples: StackSample[], god: Mlp): GodMetrics {
  let interS = 0; let uniS = 0; let interV = 0; let uniV = 0; let roadSq = 0; let roadN = 0; let lightOk = 0; let lightN = 0; let stopErr = 0; let loss = 0; let n = 0;
  const cache = { a: [] as Float32Array[] }; const dout = new Float32Array(GOD_OUT);
  for (const s of samples) {
    if (!s.godLabel) continue;
    loss += godLossGrad(god, s.godIn, s.godLabel, cache, dout);
    godForward(god, s.godIn, godOutBuf);
    const y = s.godLabel;
    for (let i = 0; i < GOD_OCC; i++) {
      const ps = godOutBuf[i] > 0.5; const ys = y[i] > 0.5;
      if (ps && ys) interS++; if (ps || ys) uniS++;
      const pv = godOutBuf[GOD_OFF.occVehicle + i] > 0.5; const yv = y[GOD_OFF.occVehicle + i] > 0.5;
      if (pv && yv) interV++; if (pv || yv) uniV++;
    }
    for (let i = 0; i < GOD_CFG.laneN; i++) { const e = (godOutBuf[GOD_OFF.road + i] - y[GOD_OFF.road + i]) * GOD_CFG.laneScale; roadSq += e * e; roadN++; }
    let am = 0; let bm = 0;
    for (let i = 0; i < 4; i++) { if (godOutBuf[GOD_OFF.light + i] > godOutBuf[GOD_OFF.light + am]) am = i; if (y[GOD_OFF.light + i] > y[GOD_OFF.light + bm]) bm = i; }
    if (bm > 0) { lightN++; if (am === bm) lightOk++; }
    if (y[GOD_OFF.stopLine] < 1) stopErr += Math.abs(godOutBuf[GOD_OFF.stopLine] - y[GOD_OFF.stopLine]) * 48;
    n++;
  }
  const k = Math.max(1, n);
  return { iouStatic: interS / Math.max(1, uniS), iouVehicle: interV / Math.max(1, uniV), roadRmse: Math.sqrt(roadSq / Math.max(1, roadN)), lightAcc: lightOk / Math.max(1, lightN), stopErr: stopErr / Math.max(1, lightN), loss: loss / k };
}

export interface GodTrainOptions { epochs?: number; lr?: number; batchSize?: number; onEpoch?: (ep: number, tr: number, va: GodMetrics) => void }

/** valSamples：独立回合的验证样本（同回合的样本高度相关，随机划分会高估精度）；缺省时取末尾 10% 的连续块 */
export function trainGod(samples: StackSample[], valSamples: StackSample[] | undefined, god: Mlp, rng: Rng, opts: GodTrainOptions = {}): { history: { train: number; val: number }[]; val: GodMetrics } {
  const epochs = opts.epochs ?? 6;
  const lr = opts.lr ?? 1e-3;
  const batchSize = opts.batchSize ?? 32;
  const labeled = samples.filter((s) => s.godLabel);
  const n = labeled.length;
  if (n < 100) return { history: [], val: evalGod(labeled, god) };
  let trainList = labeled; let valList = (valSamples ?? []).filter((s) => s.godLabel);
  if (valList.length < 50) { const nVal = Math.max(1, Math.floor(n * 0.1)); valList = labeled.slice(n - nVal); trainList = labeled.slice(0, n - nVal); }
  const trainIdx = Array.from({ length: trainList.length }, (_, i) => i);
  const opt = new Adam(god, lr);
  const gW = god.W.map((w) => new Float32Array(w.length));
  const gb = god.b.map((b) => new Float32Array(b.length));
  const cache = { a: [] as Float32Array[] };
  const dout = new Float32Array(GOD_OUT);
  const history: { train: number; val: number }[] = [];
  let trainLoss = 0;
  for (let ep = 0; ep < epochs; ep++) {
    // 学习率余弦衰减到 10%：后期细化权重，降低验证损失
    opt.lr = lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * ep / Math.max(1, epochs - 1))));
    trainLoss = 0;
    for (let i = trainIdx.length - 1; i > 0; i--) { const j = rng.int(i + 1); const t = trainIdx[i]; trainIdx[i] = trainIdx[j]; trainIdx[j] = t; }
    let inBatch = 0;
    for (let k = 0; k < trainIdx.length; k++) {
      const s = trainList[trainIdx[k]];
      trainLoss += godLossGrad(god, s.godIn!, s.godLabel!, cache, dout);
      god.backward(cache, dout, gW, gb);
      if (++inBatch === batchSize || k === trainIdx.length - 1) {
        opt.step(god, gW, gb, inBatch);
        for (const w of gW) w.fill(0); for (const b of gb) b.fill(0);
        inBatch = 0;
      }
    }
    const val = evalGod(valList, god);
    history.push({ train: trainLoss / trainIdx.length, val: val.loss });
    if (opts.onEpoch) opts.onEpoch(ep, trainLoss / trainIdx.length, val);
  }
  return { history, val: evalGod(valList, god) };
}

// ---------------------------------------------------------------------------
// PDP 行为克隆（输入 PDP_IN 维，输出 PDP_OUT 维，MSE）
// ---------------------------------------------------------------------------

export interface PdpTrainOptions { epochs?: number; lr?: number; batchSize?: number; onEpoch?: (ep: number, tr: number, va: number) => void }

export function trainPdp(pdpIn: Float32Array[], act: Float32Array[], net: Mlp, rng: Rng, opts: PdpTrainOptions = {}): { trainLoss: number; valLoss: number } {
  const epochs = opts.epochs ?? 16; const lr = opts.lr ?? 3e-3; const batchSize = opts.batchSize ?? 64;
  const n = pdpIn.length;
  if (n < 10) return { trainLoss: 0, valLoss: 0 };
  const idx = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) { const j = rng.int(i + 1); const t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
  const nVal = Math.max(1, Math.floor(n * 0.1));
  const valIdx = idx.slice(0, nVal); const trainIdx = idx.slice(nVal);
  const opt = new Adam(net, lr);
  const gW = net.W.map((w) => new Float32Array(w.length));
  const gb = net.b.map((b) => new Float32Array(b.length));
  const cache = { a: [] as Float32Array[] };
  const dout = new Float32Array(PDP_OUT);
  let trainLoss = 0; let valLoss = 0;
  for (let ep = 0; ep < epochs; ep++) {
    opt.lr = lr * (0.1 + 0.9 * 0.5 * (1 + Math.cos(Math.PI * ep / Math.max(1, epochs - 1))));
    trainLoss = 0;
    for (let i = trainIdx.length - 1; i > 0; i--) { const j = rng.int(i + 1); const t = trainIdx[i]; trainIdx[i] = trainIdx[j]; trainIdx[j] = t; }
    let inBatch = 0;
    for (let k = 0; k < trainIdx.length; k++) {
      const x = pdpIn[trainIdx[k]]; const a = act[trainIdx[k]];
      const o = net.forward(x, undefined, cache);
      let l = 0;
      for (let d = 0; d < PDP_OUT; d++) { const e = o[d] - a[d]; l += e * e; dout[d] = 2 * e / PDP_OUT; }
      trainLoss += l;
      net.backward(cache, dout, gW, gb);
      if (++inBatch === batchSize || k === trainIdx.length - 1) {
        opt.step(net, gW, gb, inBatch);
        for (const w of gW) w.fill(0); for (const b of gb) b.fill(0);
        inBatch = 0;
      }
    }
    trainLoss /= trainIdx.length;
    valLoss = 0;
    for (const vi of valIdx) { const o = net.forward(pdpIn[vi]); const a = act[vi]; for (let d = 0; d < PDP_OUT; d++) valLoss += (o[d] - a[d]) ** 2; }
    valLoss /= valIdx.length;
    if (opts.onEpoch) opts.onEpoch(ep, trainLoss, valLoss);
  }
  return { trainLoss, valLoss };
}

/** 导出 GOD 网络为可序列化对象 */
export function godPlain(god: Mlp): StackPlain['god'] { return god.toPlain(); }
