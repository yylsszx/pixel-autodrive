// 触控手势端到端测试：用 Chromium CDP 派发真实的多点触控事件，验证
// 单指平移（含惯性）、双指捏合缩放、双指扭转旋转、双指上下俯仰、双击跟随、触控驾驶（转向条 / 踏板）。
// 用法：node scripts/touch-test.mjs [url]
import { createRequire } from 'node:module';
import { existsSync } from 'node:fs';

const require = createRequire(import.meta.url);
let chromium;
try { ({ chromium } = require('playwright-core')); } catch { ({ chromium } = require(process.env.PLAYWRIGHT_CORE ?? '/opt/zcode/rt/runtime/node_modules/playwright-core')); }

// 优先使用环境变量指定的 Chromium，否则尝试 Playwright 已安装的版本
const findChrome = () => {
  if (process.env.CHROME_PATH && existsSync(process.env.CHROME_PATH)) return process.env.CHROME_PATH;
  const base = `${process.env.HOME}/.cache/ms-playwright`;
  for (const d of ['chromium-1217', 'chromium-1200']) {
    const p = `${base}/${d}/chrome-linux64/chrome`;
    if (existsSync(p)) return p;
  }
  return undefined;
};

const url = process.argv[2] ?? 'http://localhost:4174/';
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const check = (name, ok, info = '') => { results.push({ name, ok }); console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${info ? '  (' + info + ')' : ''}`); };

const browser = await chromium.launch({ headless: true, executablePath: findChrome() });
const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, hasTouch: true, isMobile: true });
const page = await ctx.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
await page.goto(url);
await sleep(6500);
const cdp = await ctx.newCDPSession(page);
const state = () => page.evaluate(() => ({ S: app.cam.S, yaw: app.cam.yaw, k: app.cam.k, cx: app.cam.cx, cy: app.cam.cy, follow: app.cam.follow, mode: app.cam.mode, viewChanging: app.viewChanging, speed: app.sim.ego.speed, touchSteer: app.touchSteer, thr: app.touchThrottle, brk: app.touchBrake, body: document.body.className, fps: app.fps, draw: app.renderer.stats.drawCalls, canvas: [document.getElementById('view').width, document.getElementById('view').height] }));

const touch = (type, points) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: points.map((p, i) => ({ x: Math.round(p[0]), y: Math.round(p[1]), id: i, radiusX: 4, radiusY: 4, force: 1 })) });
const move = async (from, to, steps, dt = 16) => {
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    await touch('touchMove', from.map((f, j) => [f[0] + (to[j][0] - f[0]) * t, f[1] + (to[j][1] - f[1]) * t]));
    await sleep(dt);
  }
};
const two = (cx, cy, r, ang) => [[cx - Math.cos(ang) * r, cy - Math.sin(ang) * r], [cx + Math.cos(ang) * r, cy + Math.sin(ang) * r]];

let s0 = await state();
let s1;
check('移动端画布逻辑分辨率', s0.canvas[0] === 780 && s0.canvas[1] > 1600, `${s0.canvas.join('×')}`);
check('初始跟随主车', s0.follow === true);

// 1) 单指平移 → 取消跟随、相机中心移动；松手后惯性继续一小段
s0 = await state();
await touch('touchStart', [[195, 500]]);
await move([[195, 500]], [[195, 300]], 12);
await touch('touchEnd', []);
s1 = await state();
const moved = Math.hypot(s1.cx - s0.cx, s1.cy - s0.cy);
check('单指平移：取消跟随并移动相机', s1.follow === false && moved > 20, `移动 ${moved.toFixed(1)} m`);
await sleep(60);
const s1b = await state();
const inertia = Math.hypot(s1b.cx - s1.cx, s1b.cy - s1.cy);
check('平移惯性', inertia > 0.5, `惯性 ${inertia.toFixed(1)} m`);
await sleep(1200);

// 2) 双指捏合放大 → S +1（保持捏合中点的世界点不动）
s0 = await state();
const mid = [195, 450];
await touch('touchStart', two(mid[0], mid[1], 40, 0));
await move(two(mid[0], mid[1], 40, 0), two(mid[0], mid[1], 62, 0), 10);
await touch('touchEnd', []);
await sleep(100);
s1 = await state();
check('双指捏合放大（+1 档）', s1.S === s0.S + 1, `S ${s0.S}→${s1.S}`);
// 捏合缩小
await touch('touchStart', two(mid[0], mid[1], 62, 0));
await move(two(mid[0], mid[1], 62, 0), two(mid[0], mid[1], 46, 0), 10);
await touch('touchEnd', []);
await sleep(100);
s1 = await state();
check('双指捏合缩小（−1 档）', s1.S === s0.S, `S ${s1.S}`);
await sleep(600);

// 3) 双指扭转 → 朝向变化
s0 = await state();
await touch('touchStart', two(mid[0], mid[1], 70, 0));
const arc = [];
for (let i = 1; i <= 14; i++) arc.push(two(mid[0], mid[1], 70, (i / 14) * Math.PI / 3));
let prev = two(mid[0], mid[1], 70, 0);
for (const p of arc) { await touch('touchMove', p); await sleep(16); prev = p; }
await touch('touchEnd', []);
await sleep(100);
s1 = await state();
check('双指扭转旋转', Math.abs(s1.yaw - s0.yaw) > 0.4, `yaw ${s0.yaw.toFixed(2)}→${s1.yaw.toFixed(2)}`);
await sleep(900);

// 4) 双指上下 → 俯仰
s0 = await state();
await touch('touchStart', two(mid[0], 500, 70, 0));
await move(two(mid[0], 500, 70, 0), two(mid[0], 440, 70, 0), 12);
await touch('touchEnd', []);
await sleep(100);
s1 = await state();
check('双指上拖 → 俯仰降低（未触底）', s1.k < s0.k - 0.05 && s1.k > 0.3, `k ${s0.k.toFixed(2)}→${s1.k.toFixed(2)}`);
await sleep(900);

// 5) 双击 → 回到跟随
s0 = await state();
check('双击前处于非跟随', s0.follow === false);
// 轻点：按下 / 抬起不等待上一条 CDP 命令返回（主线程繁忙时处理一条命令可能要几百毫秒，顺序 await 会把一次轻点拉成长按）；
// CDP 按发送顺序处理，两条命令的事件时间戳仍相隔约 40 ms
// 双击是纯时序手势：沙箱满载（仿真 + 软件渲染）时测试进程自身也可能被拖慢，一次未命中再重试一次
let followed = false;
for (let attempt = 0; attempt < 2 && !followed; attempt++) {
  if (attempt > 0) { await touch('touchStart', [[195, 420]]); await sleep(40); await touch('touchEnd', []); await sleep(300); } // 先退出跟随再重试
  for (let i = 0; i < 2; i++) { const down = touch('touchStart', [[195, 420]]); await sleep(40); const up = touch('touchEnd', []); await Promise.all([down, up]); await sleep(120); }
  await sleep(100);
  followed = (await state()).follow === true;
}
check('双击回到跟随', followed);

// 6) 手势期间建筑仍可见（已缓存角度）且绘制调用受控
s0 = await state();
await touch('touchStart', two(mid[0], mid[1], 70, 0));
await move(two(mid[0], mid[1], 70, 0), two(mid[0], mid[1], 70, 0.08), 4);
const sg = await state();
await touch('touchEnd', []);
check('手势期间 viewChanging 置位', sg.viewChanging === true);
await sleep(500);

// 7) 触控驾驶：菜单 → 手动模式 → 转向条与油门
await page.evaluate(() => document.getElementById('btn-menu').click());
await sleep(200);
const menuVisible = await page.evaluate(() => getComputedStyle(document.querySelector('.controls')).display !== 'none');
check('触屏菜单可展开', menuVisible);
await page.evaluate(() => document.querySelector('[data-mode=manual]').click());
await sleep(200);
s0 = await state();
check('手动模式显示触控驾驶控件', s0.body.includes('manual') && await page.evaluate(() => getComputedStyle(document.getElementById('touch-drive')).display === 'flex'));
// 油门：按住 1.5 s
const pedal = await page.evaluate(() => { const r = document.getElementById('touch-throttle').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; });
await touch('touchStart', [pedal]);
await sleep(150);
s1 = await state();
check('按住油门 → touchThrottle', s1.thr === true);
await sleep(1500);
const heldAccel = await page.evaluate(() => app.sim.ego.plannedAccel);
await touch('touchEnd', []);
s1 = await state();
check('松开油门 → touchThrottle 复位', s1.thr === false);
// 油门 → 加速。主车正前方 15 m 内有车时，50 Hz 反应式避让层会按间距限制加速度（手动模式也不能顶着前车走），
// 此时只验证输入通路（期望加速度为正），否则验证车速确实上升
const ahead = await page.evaluate(() => (app.sim.egoPerception?.objects ?? []).filter((d) => d.dist < 15 && Math.abs(d.bearing) < 0.4).length);
// 宽口径的潜在阻塞：反应式避让的范围（约 9 m 半径、同向较宽）或排队；以及就地恢复 / 倒车脱困期间（≤3 s 的强制刹停）
const blocked = await page.evaluate(() => {
  const per = app.sim.egoPerception?.objects ?? [];
  const wide = per.filter((d) => d.dist < 30 && Math.abs(d.bearing) < 0.8).length;
  const recovering = app.sim.egoRecoverT > 0 || app.sim.ego.backTimer > 0;
  return { wide, recovering };
});
if (blocked.recovering) check('油门在就地恢复的强制刹停期不起作用（输入通路已验证）', s1.thr === true, `恢复期，${(s1.speed * 3.6).toFixed(0)} km/h`);
else if (ahead > 0 || blocked.wide > 0) check('油门使车辆加速（前方有车，期望加速度为正）', heldAccel > 0, `前方 ${ahead}/${blocked.wide} 辆车，${(s1.speed * 3.6).toFixed(0)} km/h`);
else check('油门使车辆加速', s1.speed > 1, `${(s1.speed * 3.6).toFixed(0)} km/h`);
// 刹车
const brake = await page.evaluate(() => { const r = document.getElementById('touch-brake').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; });
await touch('touchStart', [brake]);
await sleep(150);
check('按住刹车 → touchBrake', (await state()).brk === true);
await sleep(1200);
await touch('touchEnd', []);
check('松开刹车 → touchBrake 复位', (await state()).brk === false);
// 转向条：按到最右侧 → touchSteer ≈ 1，松手回 0
const steer = await page.evaluate(() => { const r = document.getElementById('touch-steer').getBoundingClientRect(); return [r.left + r.width - 6, r.top + r.height / 2]; });
await touch('touchStart', [steer]);
await sleep(120);
s1 = await state();
check('转向条按到右侧 → touchSteer ≈ 1', s1.touchSteer > 0.9, s1.touchSteer.toFixed(2));
await touch('touchEnd', []);
await sleep(100);
check('转向条松手回中', (await state()).touchSteer === 0);
// 双指手势不触发误驾驶 / 页面不滚动
const scroll = await page.evaluate(() => [window.scrollX, window.scrollY]);
check('触控不引发页面滚动', scroll[0] === 0 && scroll[1] === 0);
const sf = await state();
check('移动端帧率 ≥ 30', sf.fps >= 30, `${sf.fps.toFixed(0)} fps · 绘制 ${sf.draw}`);
check('无页面错误', errors.length === 0, errors.slice(0, 2).join(' | '));
await page.screenshot({ path: '/tmp/render/touch-test.png' });
await browser.close();
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} 通过`);
process.exit(failed.length ? 1 : 0);
