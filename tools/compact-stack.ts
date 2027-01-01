// 把全精度全栈权重（训练器导出的 JSON）转成页面加载用的 float16 + base64 紧凑形式。
// 用法：node tools/compact-stack.ts <输入 json> <输出 json>
import { readFileSync, writeFileSync } from 'node:fs';
import { compactStack, type StackPlain } from '../src/engine/av/stack.ts';
const [inp, out] = [process.argv[2], process.argv[3]];
if (!inp || !out) { console.error('用法：node tools/compact-stack.ts <输入> <输出>'); process.exit(1); }
const full = JSON.parse(readFileSync(inp, 'utf8')) as StackPlain;
const js = JSON.stringify(compactStack(full));
writeFileSync(out, js);
console.log(`${inp} (${(readFileSync(inp, 'utf8').length / 1e6).toFixed(1)} MB) → ${out} (${(js.length / 1e6).toFixed(2)} MB)`);
