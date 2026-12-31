# Pixel Autodrive · 2.5D 像素风自动驾驶训练引擎

一座由神经网络实时**涌现**的等距像素城市，街上跑着**自进化的脚本司机**，主车在 其中用 **行为克隆 → 进化策略** 学会驾驶。零依赖前端（Vite + 原生 Canvas），浏览器与 Node 共用同一套 TypeScript 引擎。

![预览](docs/screenshot.png)

## 特性

- **神经网络涌现城市**：`CityNet`（周期性 CPPN）输出三个等级道路势场 + 密度场 + 水域场，零等值线取并集得到大道 / 主路 / 支路路网；按种子筛选（道路占比、连通性、路口数）。区块 64 m 惰性生成，整座城是一个 2048 m 的无缝环面。
- **自进化脚本司机**：NPC 由 12 维基因组（速度偏好、车头时距、礼让程度、变道意愿、分心……）驱动，IDM 跟驰 + 纯追踪转向 + 路口预约制；基因组群体随主车一起进化（适应度 = 对主车制造的压力 − 自身违规）。
- **主车训练**：66 维观测（24 线雷达 × 2 通道、路径前瞻、信号灯、规则层停车 / 让行要求）→ 66-64-32-2 的 MLP。先行为克隆（含 3 轮 DAgger 纠正），再以 BC 解为锚点做进化策略微调，最后在独立种子上按"干净回合优先"选权重。
- **可视化框架**：2:1 等距投影、软件光栅化的硬边像素精灵（车辆 32 朝向、程序化建筑 / 树木 / 路灯 / 信号灯）、地面瓦片缓存、深度排序、遮挡主车的建筑半透明透视、雷达 / 路径 / 路口叠加、像素 HUD、训练面板。
- **浏览器内训练**：Web Worker 池并行评估，不阻塞画面；同一套代码可在 Node 中训练。

## 快速开始

```bash
npm install
npm run dev        # http://localhost:5173
npm test           # 引擎 + 训练单元测试（Node 原生 TypeScript）
npm run build      # 类型检查 + 产出 dist/
```

操作：空格 暂停 · `1/2/3` 速度 · `M` 切换 教师/策略/手动 · `N` 下一回合 · `R` 重置 · 方向键 / WASD 手动驾驶 · `+/−` 缩放 · 拖拽平移 · `H` 帮助。右下角「训练」面板可在浏览器里直接训练。

## 训练

```bash
npm run train                                   # 行为克隆(+DAgger) → 进化策略 → 评估，产出 public/weights/ego_policy.json
npm run train -- --stage bc --bc-episodes 24    # 只做行为克隆
npm run train -- --stage es --init public/weights/ego_policy.json --gens 10   # 从已有权重续跑 ES
```

训练报告写在 `work/train_report.json`（`work/` 不入库）。把 `public/weights/ego_policy.json` 重新构建后，页面启动会自动加载策略（「策略」按钮可用）。

## 目录

```
src/engine/    rng · math · nn(MLP/Adam) · citynn(CityNet) · world(区块/路网/路口) · vehicle · npc/driver · sensors · reward · sim
src/train/     rollout · bc · es · npcEvo · trainer · workerCore · worker(浏览器) · client
src/render/    raster(像素光栅化) · projection · ground(瓦片) · sprites · scene · renderer
src/ui/        app(主循环/HUD/输入) · style.css
tools/         train-node / train-worker / smoke / preview / scene / render-map
tests/         engine.test.ts · train.test.ts
```

## 引擎要点

| 项 | 取值 |
|---|---|
| 物理 / 控制 | 50 Hz / 10 Hz，确定性随机流（同种子逐位一致） |
| 路网 | 64 m 区块，场采样 2 m，Marching Squares 提取中心线 |
| 路口 | 中心线交叉点 → 路口区域，进口道由中心线穿越边界提取；≥3 进口道且含主路 → 两相位信号（周期 22 s） |
| 车辆 | 中心参考运动学自行车模型，7 种车型 |
| 路权 | 集中式路口预约：先申请先通行、左转让对向、汇入时靠前者先；楔住时低优先级车倒车让行 |
| 奖励 | 进度 0.2/tick、碰撞 −20、闯灯 −15、静止 −0.05/tick（红灯 / 让行 / 排队豁免）、险情 −0.5、舒适项 −0.02～−0.03 |

## 部署

`npm run build` 产出纯静态 `dist/`，可直接部署到 Cloudflare Pages（`npx wrangler pages deploy dist --project-name pixel-autodrive`）或任意静态托管。

## 训练结果（2 核沙箱，约 2.5 分钟）

固定 8 个独立回合（seed 7000–7007，45 s，12 辆 NPC）上的对比：

| 驾驶者 | 平均回报 | 干净回合 | 行驶距离 |
|---|---|---|---|
| 脚本教师 | 24.0 | 75% | 220 m |
| **训练后的策略（BC + DAgger）** | **28.2** | **100%** | **223 m** |

策略网络 66→64→32→2，输出 [转向, 期望车速]，底层控制器跟踪期望车速，规则层给出停车 / 让行要求并作为紧急制动安全盾。进化策略在 10 代内未能在独立种子上超过 BC 解，最终选择自动回退到 BC 权重（选择逻辑：干净回合 ≥ 75% 的候选中比回报）。

## 已知限制

- 进化策略在回合级噪声下收敛较慢，短预算内未必优于 BC 解；最终选择以"独立种子上干净回合优先"兜底。
- 信号相位为两相位固定配时，路口区域可能彼此相邻，个别路口仍会出现 NPC 楔住（已加倒车让行与卡死回收）。
- 策略依赖规则层给出的停车 / 让行信号与前瞻路径，并非端到端传感器到控制。
