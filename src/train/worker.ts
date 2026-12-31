// 浏览器 Web Worker 入口：执行回合评估任务（持有自己的城市 / 世界实例）
import { WorkerCore } from './workerCore.ts';

const core = new WorkerCore(1);
type Msg = { id: string; type: string; payload: { items?: Float32Array[]; seeds: number[]; npcGenomes?: Float32Array[]; theta?: Float32Array | null; warMix?: number } };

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
      default: throw new Error('unknown task ' + m.type);
    }
    (self as unknown as { postMessage: (m: unknown) => void }).postMessage({ id: m.id, result });
  } catch (err) {
    (self as unknown as { postMessage: (m: unknown) => void }).postMessage({ id: m.id, error: String(err) });
  }
};
