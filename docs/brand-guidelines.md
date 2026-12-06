# LinkRadar Brand Guidelines v1.0

> Last updated: 2026-12-06
> Status: Draft (Pending Human Checkpoint Approval)
> Scope: LinkRadar Web Observatory (`web/linkradar/dist/index.html`) & HPC Course Presentation Assets

## Quick Reference

| Element | Value |
|---------|-------|
| Brand Name | **LinkRadar**（关键节点观察台） |
| Positioning | 精密网络拓扑观测台 · 高性能计算科研与教学交互报告 |
| Primary Brand Color | **Radar Navy** `#062552` |
| Brand Accent | **Radar Cyan** `#00B4E6`（装饰/高亮）/ **Deep Cyan** `#0284C7`（AA 级交互文本） |
| Analytical Secondary | **Precision Teal** `#0D7A6F` / **Signal Amber** `#D96B27`（Top-10 枢纽高亮） |
| Canvas Surface | **Ice Lab Canvas** `#F4F7FB` + **Pure Paper Card** `#FFFFFF` |
| Typography | `IBM Plex Sans` / `Microsoft YaHei`（正文与标题）· `JetBrains Mono` / `Consolas`（数据与代码） |
| Voice & Tone | 严谨、克制、深入浅出、数据可审计（Scientific, Clear, Rigorous, Approachable） |

---

## 1. Visual Diagnosis: Why Rebrand the Web UI?

对现有 `web/linkradar/dist/` 界面审计发现三处核心视觉断层：
1. **Logo 与界面色彩割裂**：官方 `LinkRadar.png` / `LinkRadar_logo.png` 为高辨识度的**深海蓝 (`#062552`) + 雷达青 (`#00B4E6`)**，而现有 `app.css` 采用偏灰绿的草木色系（`#f3f5f1` / `#167d70`），品牌感不统一。
2. **数据层级偏平**：KPI 指标卡、表格、侧边导航、交互子图和教学模块缺乏现代科研仪表盘的景深层次、状态反馈与等宽数字对齐节奏。
3. **跨载体视觉不连贯**：PPT 汇报已确立清爽浅蓝灰（`#F4F7FB`）+ 深海蓝（`#062552`）+ 雷达青（`#00B4E6`）的统一科研风格，Web 界面需要与之对齐，形成完整的作品集与汇报体验。

---

## 2. Color Palette

### Primary Brand Colors（源自官方 LinkRadar Logo）

| Name | Hex | RGB | Usage |
|------|-----|-----|-------|
| Radar Navy | `#062552` | `rgb(6, 37, 82)` | 主标题、核心导航高亮、品牌锚点、高对比主文字 |
| Radar Navy Mid | `#0F3A75` | `rgb(15, 58, 117)` | 次级深色标题、交互 Hover 深态 |
| Radar Cyan | `#00B4E6` | `rgb(0, 180, 230)` | 雷达扫描指示条、图表渐变、进度与活跃边线 |
| Deep Cyan (AA Text) | `#0284C7` | `rgb(2, 132, 199)` | 链接、节点 ID、交互标签（满足白底 WCAG AA ≥ 4.5:1） |

### Secondary & Analytical Accent Colors（与现有 SVG/PNG 图表自然衔接）

| Name | Hex | RGB | Usage |
|------|-----|-----|-------|
| Precision Teal | `#0D7A6F` | `rgb(13, 122, 111)` | 验证通过状态、优化链路标识、对比曲线主色 |
| Signal Amber | `#D96B27` | `rgb(217, 107, 39)` | Top-10 高介数枢纽高亮、选中柱条、关键观察提示 |
| Amber Soft | `#FFF4EC` | `rgb(255, 244, 236)` | 边界说明与警告提示底色 |

### Neutral Observatory Palette（清爽科研浅色基底）

| Name | Hex | RGB | Usage |
|------|-----|-----|-------|
| Canvas Background | `#F4F7FB` | `rgb(244, 247, 251)` | 页面主背景（低眩光、适合长时间阅读与投影） |
| Surface Paper | `#FFFFFF` | `rgb(255, 255, 255)` | 面板卡片、表格主体、侧栏背景 |
| Surface Subtle | `#EDF3FA` | `rgb(237, 243, 250)` | 表头、指标卡微底、公式卡、代码块底色 |
| Border Default | `#D8E2EE` | `rgb(216, 226, 238)` | 卡片描边、细分割线 |
| Border Strong | `#BAC9DC` | `rgb(186, 201, 220)` | 表单边框、聚焦态外框 |
| Text Primary | `#10243E` | `rgb(16, 36, 62)` | 正文主文字（白底对比度 > 14:1，AAA） |
| Text Secondary | `#4F647E` | `rgb(79, 100, 126)` | 辅助说明、图注、页脚元数据（对比度 > 5.8:1，AA） |

### Semantic Status Colors（用于实验跟踪表 R001–R037 与核验提示）

| State | Text / Accent | Background | Usage |
|-------|---------------|------------|-------|
| `DONE` / Success | `#0D7A6F` | `#E6F6F3` | 已完成验证与通过项 |
| `DONE_WITH_LIMITS` / Caution | `#B45309` | `#FEF3C7` | 带范围说明的实测项、基线筛查提示 |
| `TODO` / Neutral | `#475569` | `#F1F5F9` | 待办或保留项 |
| `DEFERRED` / Info | `#0369A1` | `#E0F2FE` | 条件延后项 |

### Accessibility Guardrails
- 正文 `#10243E` 在 `#FFFFFF` 与 `#F4F7FB` 上均达到 **WCAG AAA (>12:1)**。
- 交互文字与链接禁止直接使用亮青 `#00B4E6`（白底对比度不足），必须使用 `#0284C7` 或 `#062552`。
- 所有可聚焦元素提供清晰可见的 `focus-visible` 环（`2px solid #0284C7` + `2px` 偏移）。

---

## 3. Typography

### Font Stack（本地零依赖优先，保证离线/GitHub Pages 瞬时清晰）

```css
--font-display: 'Segoe UI Variable Display', 'Microsoft YaHei UI', 'PingFang SC', system-ui, sans-serif;
--font-body: 'Segoe UI', 'Microsoft YaHei', 'PingFang SC', system-ui, sans-serif;
--font-mono: 'JetBrains Mono', 'Cascadia Code', 'Consolas', ui-monospace, monospace;
--font-math: 'Cambria Math', 'STIX Two Math', math;
```

### Type Scale & Data Formatting

| Element | Size | Weight | Line Height | Notes |
|---------|------|--------|-------------|-------|
| Page H1 | `30px` (`clamp(24px, 2.4vw, 32px)`) | `700` | `1.2` | 紧缩字距 `-0.02em` |
| Panel H2 / H3 | `18px–20px` | `650` | `1.3` | 配合上方 11px 大写 Kicker |
| KPI Metric Value | `28px` | `700` | `1.15` | 强制 `tabular-nums` 等宽数字 |
| Body Copy | `14px` | `400` | `1.65` | 适合中文科研文档长阅读 |
| Table / Data Cell | `12.5px` | `400–600` | `1.5` | 数值列强制 `font-variant-numeric: tabular-nums` |
| Eyebrow / Kicker | `11px` | `700` | `1.2` | `letter-spacing: 0.12em`，大写英文标签 |

---

## 4. Logo Usage

- **侧栏主标志**：使用 `assets/LinkRadar.png`（水平完整版），宽度 `176px`，周围保留至少 `12px` 留白，置于纯白或极浅冰蓝底色之上，确保深蓝字标与雷达青扫描扇区高对比度呈现。
- **浏览器图标**：使用 `assets/LinkRadar_logo.png`。
- **禁止事项**：禁止拉伸变形、禁止置于深色杂乱背景上而不加浅色底板、禁止给 Logo 叠加滤镜变色。

---

## 5. Voice, Tone & Visual Boundaries

### Brand Personality
- **精密可审计（Precision & Auditable）**：像科学仪器与天文观测台一样清晰呈现数据、指纹与误差范围。
- **深入浅出（Accessible Clarity）**：教学页（`04 Brandes算法`）与优化页（`05 优化链路`）用直观层次降低理解门槛，不堆砌花哨动效。
- **诚实克制（Scientifically Honest）**：显著区分实测与外推、通过与带限条件，绝不隐藏警告与边界说明。

### Visual Boundaries（本次改版硬性约束）
1. **数据元素 100% 保留**：四张数据集（Facebook / ca-GrQc / YouTube / as-skitter）、全部 7 个视图（01–06 与 0Z）、所有 DOM `id` / `data-*` / `class` 钩子与 `app.js` / `youtube.js` / `as-skitter.js` / `theory.js` 的交互绑定必须完整保留。
2. **单文件交付约束**：所有样式与排版升级直接落地于 `web/linkradar/dist/index.html` 中（内联设计系统 Token 与样式覆盖），不破坏原有脚本与导出数据资产。
3. **无外网依赖**：页面在离线本地 HTTP 服务与 GitHub Pages 上均需完整渲染，不强依赖外部 CDN 字体或图标库。
4. **避免的反模式**：禁用霓虹赛博朋克黑底、禁用无意义弹跳动画、禁用低对比度浅青文字、禁用破坏数据可读性的过度玻璃拟态模糊。

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-12-06 | Initial LinkRadar brand guidelines unified with official Navy/Cyan logo and HPC observatory aesthetic |
