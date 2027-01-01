// 浏览器 Web Worker 入口：执行回合评估任务（持有自己的城市 / 世界实例）
import { WorkerCore } from './workerCore.ts';
import { packStackSamples, unpackStackSamples, trainGod, trainPdp, type StackSamplePack } from './stack.ts';
import { netFromPlain, type NetPlain, PDP_IN, PDP_OUT } from '../engine/av/stack.ts';
import { Rng } from '../engine/rng.ts';

type TrainMsg = { pack: StackSamplePack; valPack: StackSamplePack; net: NetPlain; opts: { epochs?: number; lr?: number; batchSize?: number }; pdpIn?: Float32Array; act?: Float32Array };
const post = (m: unknown, t?: Transferable[]) => (self as unknown as { postMessage: (m: unknown, tr?: Transferable[]) => void }).postMessage(m, t);
const progress = (id: string, text: string) => post({ id, progress: text });

const core = new WorkerCore(1);
type Msg = { id: string; type: string; payload: { items?: Float32Array[]; seeds: number[]; npcGenomes?: Float32Array[]; theta?: Float32Array | null; warMix?: number; god?: import('../engine/av/stack.ts').StackPlain['god'] | null; pdpTheta?: Float32Array | null; stack?: { god: import('../engine/av/stack.ts').StackPlain['god']; pdpTheta: Float32Array } } };

self.onmessage = (e: MessageEvent<Msg>) => {
  const m = e.data;
  try {
    let result: unknown;
    switch (m.type) {
      case 'evalThetas': result = core.evalThetas(m.payload.items ?? [], m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.warMix ?? 0); break;
      case 'evalNpc': result = core.evalNpc(m.payload.items ?? [], m.payload.theta as Float32Array, m.payload.seeds, m.payload.warMix ?? 0); break;
      case 'collect': {
        const samples = core.collect(m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.theta ?? undefined, m.payload.warMix ?? 0);
        // 打包为平铺缓冲区传输，避免结构化克隆开销
        const n = samples.length; const obsLen = samples[0]?.obs.length ?? 63;
        const obs = new Float32Array(n * obsLen); const act = new Float32Array(n * 2);
        samples.forEach((s, i) => { obs.set(s.obs, i * obsLen); act[2 * i] = s.act[0]; act[2 * i + 1] = s.act[1]; });
        (self as unknown as { postMessage: (m: unknown, t?: Transferable[]) => void }).postMessage({ id: m.id, result: { obs, act, obsLen } }, [obs.buffer, act.buffer]);
        return;
      }
      case 'measure': result = [core.measure(m.payload.theta ?? null, m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.warMix ?? 0)]; break;
      case 'collectStack': {
        const pack = packStackSamples(core.collectStack(m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.warMix ?? 0, m.payload.stack));
        const transfer = [pack.godIn.buffer, pack.pdpAct.buffer, pack.ego.buffer, pack.nav.buffer, pack.threat.buffer];
        if (pack.godLabel) transfer.push(pack.godLabel.buffer);
        (self as unknown as { postMessage: (m: unknown, t?: Transferable[]) => void }).postMessage({ id: m.id, result: pack }, transfer);
        return;
      }
      case 'evalStackPdp': result = core.evalStackPdp(m.payload.items ?? [], m.payload.god!, m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.warMix ?? 0); break;
      case 'measureStack': result = [core.measureStack(m.payload.god ?? null, m.payload.pdpTheta ?? null, m.payload.seeds, m.payload.npcGenomes ?? [], m.payload.warMix ?? 0)]; break;
      // 监督训练放在 Worker 里跑（页面不卡顿）：训练期间按轮次回传进度文字，结束时回传训练后的网络
      case 'trainGod': {
        const q = m.payload as unknown as TrainMsg; const net = netFromPlain(q.net);
        const res = trainGod(unpackStackSamples(q.pack), unpackStackSamples(q.valPack), net, new Rng(7), { ...q.opts, onEpoch: (ep, tr, va) => progress(m.id, `GOD 大网 轮次 ${ep + 1}：损失 ${tr.toFixed(3)} 验证 ${va.loss.toFixed(3)}（占用 IoU ${va.iouStatic.toFixed(2)}/${va.iouVehicle.toFixed(2)}，车道 RMSE ${va.roadRmse.toFixed(2)} m，红绿灯 ${(va.lightAcc * 100).toFixed(0)}%）`) });
        result = { god: net.toPlain(), val: res.val, history: res.history };
        break;
      }
      case 'trainPdp': {
        const q = m.payload as unknown as TrainMsg; const net = netFromPlain(q.net);
        const n = (q.pdpIn!.length / PDP_IN) | 0; const xs: Float32Array[] = []; const as: Float32Array[] = [];
        for (let i = 0; i < n; i++) { xs.push(q.pdpIn!.subarray(i * PDP_IN, (i + 1) * PDP_IN)); as.push(q.act!.subarray(i * PDP_OUT, (i + 1) * PDP_OUT)); }
        const res = trainPdp(xs, as, net, new Rng(11), { ...q.opts, onEpoch: (ep, tr, va) => progress(m.id, `PDP 行为克隆 轮次 ${ep + 1}：训练损失 ${tr.toFixed(4)} 验证 ${va.toFixed(4)}`) });
        result = { net: net.toPlain(), trainLoss: res.trainLoss, valLoss: res.valLoss };
        break;
      }
      default: throw new Error('unknown task ' + m.type);
    }
    (self as unknown as { postMessage: (m: unknown) => void }).postMessage({ id: m.id, result });
  } catch (err) {
    (self as unknown as { postMessage: (m: unknown) => void }).postMessage({ id: m.id, error: String(err) });
  }
};
