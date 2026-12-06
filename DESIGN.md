# LinkRadar Design System & UI Verification (`DESIGN.md`)

> Last updated: 2026-12-06
> Surface: `web/linkradar/dist/index.html` (Static Precision Network Observatory)
> Mode: **Operate + Read** (Analytical Dashboard + Interactive Educational Reference)
> Workflow: SkillWeave `Web Frontend Full` (`/brand` → `/ui-ux-pro-max` → `/design-system` → `/ui-styling` → `/impeccable`)

---

## 1. Visual World & Brand Direction

- **Aesthetic**: **Precision Network Observatory** — crisp, light, zero-glare scientific workspace unified with the official LinkRadar Logo (`#062552` Radar Navy + `#00B4E6` Radar Cyan) and the HPC course presentation deck (`#F4F7FB` Ice Canvas).
- **Delivery Constraint**: 100% of existing data elements, 4 datasets (`Facebook`, `ca-GrQc`, `YouTube`, `as-skitter`), 7 interactive views (`01`–`06`, `0Z`), DOM IDs, and JS scripts (`app.js`, `youtube.js`, `as-skitter.js`, `theory.js`) remain intact. All design system tokens and component styling are delivered directly inside `<style id="linkradar-design-system">` in `web/linkradar/dist/index.html` with zero external CDN dependencies.

---

## 2. Three-Layer Token Architecture

Source of truth:
- `docs/brand-guidelines.md` (Brand Identity)
- `design-system/linkradar/MASTER.md` (Design System Rules & Anti-Patterns)
- `design-system/linkradar/tokens.json` → `design-system/linkradar/tokens.css` (3-Layer CSS Variables)

| Layer | Examples | Purpose |
|-------|----------|---------|
| **Primitive** | `--primitive-color-navy-900: #062552`, `--primitive-color-cyan-500: #00B4E6`, `--primitive-color-slate-50: #F4F7FB`, `--primitive-space-6: 24px`, `--primitive-radius-lg: 14px` | Raw immutable scale values |
| **Semantic** | `--color-bg-canvas`, `--color-text-heading`, `--color-link-default: #0284C7` (WCAG AA), `--color-accent-teal: #0D7A6F`, `--color-accent-amber: #D96B27`, `--color-status-done-fg/bg` | Intent-based theming & contrast guarantees |
| **Component** | `--sidebar-width: 252px`, `--panel-radius`, `--panel-shadow`, `--metric-bg`, `--table-head-bg`, `--table-row-active-bg` | Scoped per-component styling |

---

## 3. Component & Craft-Floor Standards Applied

- **Browser Surfaces Themed**: Custom `::selection` (`#E0F4FD` / `#062552`), `caret-color`, thin palette-matched scrollbars (`scrollbar-color` + `::-webkit-scrollbar`), and `font-variant-numeric: tabular-nums` on all numeric metrics, rankings, and tables.
- **No One-Sided Borders on Rounded Boxes**: Replaced left/top accent stripes on `.nav.active`, `.metric`, `.insight`, `.concept-pair`, `.mode-card`, `.method-note`, and `.finding-card` with clean full-perimeter borders, tinted surfaces, and subtle leading status dots.
- **Motion Discipline**: Pure-CSS view fade-in (`220ms cubic-bezier(0.2, 0.8, 0.2, 1)`) gated behind `@media (prefers-reduced-motion: no-preference)`; zero layout-shifting hover transforms.
- **Accessibility**: Visible `2px solid var(--color-focus-ring)` focus outlines, WCAG AA+ contrast (`#0284C7` for interactive text/links rather than raw `#00B4E6`; `#10243E` on `#FFFFFF` > 14:1 AAA), keyboard-operable table rows and SVG nodes.

---

## 4. Visual QA, Audit & Hardening Record

Verified live on `http://127.0.0.1:8765/` across Desktop (`1440×900`) and Mobile (`375×812`):

- **Console Health**: **0 JS console errors** across all 7 tabs (`01`–`06`, `0Z`), dataset switching (`Facebook` → `YouTube`), Top-10 bar selection, SVG node clicking, search/sort/pagination, and Brandes 6-step walkthrough.
- **Responsive Verification**: Zero page-level horizontal overflow at `375px` (`body` width `364.8px <= 375px`), clean `2×2` KPI grid, wrapped mobile nav, and isolated horizontal table scrolling.
- **Post-QA Polish Fixes Landed in `index.html`**:
  1. Pinned `Run ID` (`R001–R037`) as `position: sticky; left: 0` in the `0Z` Experiment Register table so row IDs remain visible while scrolling horizontally.
  2. Added `white-space: nowrap` and `112px` width to the `优先级` column so `CONDITIONAL` no longer breaks mid-word.
  3. Synchronized `.nav` tab transition to eliminate mid-transition text-color lag on rapid tab switches.
  4. Tuned mobile `.network` subgraph container height to `260px` (`<=750px`) to eliminate excess vertical dot-grid whitespace.
- **Token Audit (`validate-tokens.cjs`)**: Zero hardcoded hex color violations in the newly authored `<style id="linkradar-design-system">` layer in `index.html` (legacy violations exist only in untouched `app.css` and `app.js`, which are preserved per scope).
