// Node Worker 线程入口：接收评估任务并返回结果
import { parentPort } from 'node:worker_threads';
import { WorkerCore } from '../src/train/workerCore.ts';
import type { Sample } from '../src/train/rollout.ts';
import { packStackSamples } from '../src/train/stack.ts';

const core = new WorkerCore(Number(process.argv[2] ?? 1));
type Msg = { id: string; type: string; payload: Record<string, unknown> & { items?: unknown[]; seeds?: number[]; npcGenomes?: Float32Array[]; theta?: Float32Array | null; god?: import('../src/engine/av/stack.ts').StackPlain['god'] | null; pdpTheta?: Float32Array | null; stack?: { god: import('../src/engine/av/stack.ts').StackPlain['god']; pdpTheta: Float32Array } } };
parentPort!.on('message', (m: Msg) => {
  try {
    let result: unknown;
    switch (m.type) {
      case 'evalThetas': result = core.evalThetas(m.payload.items as Float32Array[], m.payload.seeds ?? [], m.payload.npcGenomes ?? [], (m.payload.warMix as number) ?? 0); break;
      case 'evalNpc': result = core.evalNpc(m.payload.items as Float32Array[], m.payload.theta as Float32Array, m.payload.seeds ?? [], (m.payload.warMix as number) ?? 0); break;
      case 'collect': result = core.collect(m.payload.seeds ?? [], m.payload.npcGenomes ?? [], m.payload.theta ?? undefined, (m.payload.warMix as number) ?? 0); break;
      case 'measure': result = [core.measure(m.payload.theta ?? null, m.payload.seeds ?? [], m.payload.npcGenomes ?? [], (m.payload.warMix as number) ?? 0)]; break;
      case 'collectStack': result = packStackSamples(core.collectStack(m.payload.seeds ?? [], m.payload.npcGenomes ?? [], (m.payload.warMix as number) ?? 0, m.payload.stack)); break;
      case 'evalStackPdp': result = core.evalStackPdp(m.payload.items as Float32Array[], m.payload.god!, m.payload.seeds ?? [], m.payload.npcGenomes ?? [], (m.payload.warMix as number) ?? 0); break;
      case 'measureStack': result = [core.measureStack(m.payload.god ?? null, m.payload.pdpTheta ?? null, m.payload.seeds ?? [], m.payload.npcGenomes ?? [], (m.payload.warMix as number) ?? 0)]; break;
      default: throw new Error('unknown task ' + m.type);
    }
    parentPort!.postMessage({ id: m.id, result });
  } catch (e) {
    parentPort!.postMessage({ id: m.id, error: String(e) });
  }
});
export type { Sample };
