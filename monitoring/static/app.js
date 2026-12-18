"use strict";

// Browser state controls presentation only. Every server request is read-only.
const $ = id => document.getElementById(id);
const state = {run: "", tab: "overview",
  snapshot: null, loadedRun: null, start: null, end: null, epoch: 0, controller: null, loading: false, charts: new Map()};
const integer = new Intl.NumberFormat("en-US", {maximumFractionDigits: 0});
const compact = new Intl.NumberFormat("en-US", {notation: "compact", maximumFractionDigits: 2});
const present = v => typeof v === "number" && Number.isFinite(v);
const fmt = v => present(v) ? integer.format(v) : "—";
const lossFmt = v => present(v) ? v.toFixed(4) : "—";
const tickFmt = v => !present(v) ? "—" : (v !== 0 && Math.abs(v) < .001 ? v.toExponential(1) : compact.format(v));
const contextFmt = v => present(v) ? `${Math.round(v / 1024)}K` : "—";
const duration = seconds => {
  if (!present(seconds)) return "—";
  if (seconds < 60) return `${Math.max(0, Math.floor(seconds))}초`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}분`;
  if (seconds < 86400) return `${(seconds / 3600).toFixed(1)}시간`;
  return `${(seconds / 86400).toFixed(1)}일`;
};
const palette = () => ["--accent", "--blue", "--purple", "--amber"].map(v => getComputedStyle(document.body).getPropertyValue(v).trim());
const stageColor = name => {
  const index = (state.snapshot?.stages || []).findIndex(s => s.name === name);
  return palette()[Math.max(0, index) % 4];
};

function notice(message) { $("notice").textContent = message; $("notice").hidden = !message; }
function options(select, entries, fallback) {
  const value = select.value;
  select.replaceChildren(...entries.map(([id, label]) => {
    const option = document.createElement("option"); option.value = id; option.textContent = label; return option;
  }));
  select.value = entries.some(e => String(e[0]) === value) ? value : (fallback ?? entries[0]?.[0] ?? "");
}
async function api(path, signal) {
  const response = await fetch(path, {cache: "no-store", signal});
  if (!response.ok) { const error = new Error(`조회 실패 (${response.status})`); error.status = response.status; throw error; }
  return response.json();
}
function baseParams() {
  const params = new URLSearchParams({axis: $("axis").value, limit: "1200"});
  if ($("stage").value) params.set("stage", $("stage").value);
  if (state.start !== null) params.set("start", state.start);
  if (state.end !== null) params.set("end", state.end);
  return params;
}
async function series(metric, extra = {}, signal) {
  const params = baseParams(); params.set("metric", metric);
  for (const [key, value] of Object.entries(extra)) params.set(key, value);
  return api(`/api/runs/${encodeURIComponent(state.run)}/series?${params}`, signal);
}
function curves(data, {label = "", color = null, scale = 1, smooth = false} = {}) {
  const result = [];
  for (const curve of data.curves) {
    const name = label ? `${label} · ${curve.stage}` : curve.stage;
    const item = {name, color: color || stageColor(curve.stage),
      points: curve.points.map(([x, y]) => [x, y * scale]), opacity: smooth ? .25 : 1,
      count: curve.count, markers: data.subset === "validation"};
    result.push(item);
    if (smooth && curve.smoothed.length) result.push({...item, name: `${name} · 이동평균`, opacity: 1,
      points: curve.smoothed.map(([x, y]) => [x, y * scale]), hideLegend: true});
  }
  return result;
}
function setChart(id, data, settings = {}) {
  state.charts.set(id, {data, settings});
  if ($(id).closest("[role=tabpanel]")?.hidden) return;
  drawChart($(id), data, settings);
}

const NS = "http://www.w3.org/2000/svg";
function svgNode(name, attributes = {}, text = null) {
  const node = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text !== null) node.textContent = text;
  return node;
}
function nearest(points, x) {
  let lo = 0, hi = points.length;
  while (lo < hi) { const mid = (lo + hi) >> 1; if (points[mid][0] < x) lo = mid + 1; else hi = mid; }
  if (!lo) return points[0];
  if (lo === points.length) return points.at(-1);
  return Math.abs(points[lo][0] - x) < Math.abs(points[lo - 1][0] - x) ? points[lo] : points[lo - 1];
}
function drawChart(container, input, settings) {
  container.replaceChildren();
  const data = input.filter(c => c.points.length);
  if (!data.length) {
    const empty = document.createElement("div"); empty.className = "chart-empty";
    empty.textContent = "해당 조건의 기록이 아직 없습니다.";
    const hint = document.createElement("small");
    hint.textContent = state.start !== null ? "선택 범위를 초기화하거나 단계·context를 변경해 보세요." : "평가가 실행되면 자동으로 표시합니다.";
    empty.append(hint); container.append(empty); return;
  }
  const width = Math.max(290, container.clientWidth), height = 240;
  const margin = {left: 51, right: 18, top: 19, bottom: 38};
  const w = width - margin.left - margin.right, h = height - margin.top - margin.bottom;
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const curve of data) for (const [x, y] of curve.points) {
    xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
  }
  if (present(settings.threshold)) { ymin = Math.min(ymin, settings.threshold); ymax = Math.max(ymax, settings.threshold); }
  if (xmin === xmax) { const gap = Math.max(1, Math.abs(xmin) * .02); xmin -= gap; xmax += gap; }
  const padding = Math.max((ymax - ymin) * .09, Math.abs(ymax) * .01, 1e-12);
  ymin -= padding; ymax += padding;
  const sx = x => margin.left + (x - xmin) / (xmax - xmin) * w;
  const sy = y => margin.top + (ymax - y) / (ymax - ymin) * h;
  const ix = x => xmin + (x - margin.left) / w * (xmax - xmin);
  const svg = svgNode("svg", {viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `${settings.title || "학습 지표"}. X축 ${$("axis").value === "step" ? "학습 step" : "누적 토큰"}`});
  const title = svgNode("title", {}, `${settings.title || "학습 지표"}: ${data.map(c => c.name).join(", ")}`); svg.append(title);
  for (let i = 0; i <= 4; i++) {
    const y = margin.top + h / 4 * i;
    svg.append(svgNode("line", {x1: margin.left, x2: width - margin.right, y1: y, y2: y, class: "grid-line"}));
    svg.append(svgNode("text", {x: margin.left - 9, y: y + 3, "text-anchor": "end", class: "axis-label"}, tickFmt(ymax - (ymax - ymin) * i / 4)));
  }
  for (let i = 0; i <= 4; i++) {
    const x = xmin + (xmax - xmin) * i / 4;
    svg.append(svgNode("text", {x: sx(x), y: height - 17, "text-anchor": "middle", class: "axis-label"}, tickFmt(x)));
  }
  for (const stage of state.snapshot?.stages || []) {
    const x = $("axis").value === "step" ? stage.start_step : stage.start_step * (state.snapshot.tokens_per_update || 0);
    if (x <= xmin || x >= xmax) continue;
    svg.append(svgNode("line", {x1: sx(x), x2: sx(x), y1: margin.top, y2: margin.top + h, class: "boundary-line"}));
  }
  if (present(settings.threshold)) {
    svg.append(svgNode("line", {x1: margin.left, x2: width - margin.right, y1: sy(settings.threshold), y2: sy(settings.threshold),
      stroke: palette()[3], "stroke-dasharray": "5 5", opacity: ".75"}));
    svg.append(svgNode("text", {x: width - margin.right, y: sy(settings.threshold) - 5, "text-anchor": "end", class: "axis-label"}, `clip ${settings.threshold}`));
  }
  for (const curve of data) {
    const path = curve.points.map(([x, y], i) => `${i ? "L" : "M"}${sx(x).toFixed(2)},${sy(y).toFixed(2)}`).join(" ");
    svg.append(svgNode("path", {d: path, stroke: curve.color, opacity: curve.opacity, class: "series-path"}));
    if (curve.points.length === 1 || (curve.markers && curve.points.length < 180))
      for (const [x, y] of curve.points) svg.append(svgNode("circle", {cx: sx(x), cy: sy(y), r: 2.5, fill: curve.color}));
  }
  const brush = svgNode("rect", {class: "chart-brush", y: margin.top, height: h, width: 0});
  const cursor = svgNode("line", {class: "hover-line", y1: margin.top, y2: margin.top + h, visibility: "hidden"});
  svg.append(brush, cursor);
  const tooltip = document.createElement("div"); tooltip.className = "chart-tooltip"; tooltip.hidden = true;
  const legend = document.createElement("div"); legend.className = "chart-legend";
  for (const curve of data.filter(c => !c.hideLegend)) {
    const item = document.createElement("span"); item.className = "legend-item";
    const swatch = document.createElement("span"); swatch.className = "legend-swatch"; swatch.style.setProperty("--series-color", curve.color);
    item.append(swatch, document.createTextNode(curve.name)); legend.append(item);
  }
  container.append(svg, legend, tooltip);
  let drag = null;
  const pointerX = event => (event.clientX - svg.getBoundingClientRect().left) / svg.getBoundingClientRect().width * width;
  svg.addEventListener("pointermove", event => {
    const px = Math.min(width - margin.right, Math.max(margin.left, pointerX(event)));
    const x = ix(px);
    if (drag !== null) { brush.setAttribute("x", Math.min(drag, px)); brush.setAttribute("width", Math.abs(drag - px)); return; }
    cursor.setAttribute("x1", px); cursor.setAttribute("x2", px); cursor.setAttribute("visibility", "visible");
    const lines = [`${$("axis").value === "step" ? "Step" : "Tokens"} ≈ ${fmt(x)}`];
    for (const curve of data) {
      const p = nearest(curve.points, x);
      lines.push(`${curve.name}  ${Math.abs(p[1]) > 0 && Math.abs(p[1]) < .001 ? p[1].toExponential(4) : p[1].toFixed(4)}  (@ ${fmt(p[0])})`);
    }
    tooltip.textContent = lines.join("\n"); tooltip.hidden = false;
    tooltip.style.left = `${Math.min(container.clientWidth - tooltip.offsetWidth - 6, Math.max(6, px + 12))}px`;
    tooltip.style.top = "18px";
  });
  svg.addEventListener("pointerleave", () => { tooltip.hidden = true; cursor.setAttribute("visibility", "hidden"); });
  svg.addEventListener("pointerdown", event => {
    if (event.button !== 0 || event.pointerType === "touch") return;
    const x = pointerX(event); if (x < margin.left || x > width - margin.right) return;
    drag = x; tooltip.hidden = true; svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointerup", event => {
    if (drag === null) return;
    const x = Math.min(width - margin.right, Math.max(margin.left, pointerX(event))), first = drag;
    drag = null; brush.setAttribute("width", 0);
    if (Math.abs(first - x) > 10) { state.start = Math.max(0, ix(Math.min(first, x))); state.end = ix(Math.max(first, x)); refresh(); }
  });
  svg.addEventListener("pointercancel", () => { drag = null; brush.setAttribute("width", 0); });
  svg.addEventListener("dblclick", resetRange);
}

function renderSummary(snapshot) {
  const s = snapshot, latest = s.latest_train, validation = s.latest_validation;
  const progress = present(s.planned_train_tokens) && s.planned_train_tokens > 0 && present(s.tokens_seen)
    ? s.tokens_seen / s.planned_train_tokens * 100 : null;
  $("progress-value").textContent = progress !== null ? `${progress.toFixed(2)}%` : "—";
  $("progress-fill").style.width = `${Math.min(100, Math.max(0, progress || 0))}%`;
  $("progress-detail").textContent = `Step ${fmt(s.step)} / ${fmt(s.total_steps)}`;
  $("tokens-value").textContent = present(s.tokens_seen) ? compact.format(s.tokens_seen) : "—";
  $("tokens-detail").textContent = `목표 ${present(s.planned_train_tokens) ? compact.format(s.planned_train_tokens) : "—"} tokens`;
  $("train-value").textContent = lossFmt(latest.loss);
  $("train-detail").textContent = latest.stage ? `${latest.stage} · Step ${fmt(latest.step)}` : "Train 기록 대기";
  $("validation-value").textContent = lossFmt(validation?.loss);
  $("validation-detail").textContent = validation ? `${validation.stage} · Step ${fmt(validation.step)}` : "4K 평가 기록 대기";
  $("speed-value").textContent = fmt(s.recent_tokens_per_second);
  $("speed-detail").textContent = present(s.stage_eta_train_seconds)
    ? `현재 단계 잔여 연산 약 ${duration(s.stage_eta_train_seconds)}` : "해당 단계의 처리량 기록 대기";
  const statuses = {running: "진행 기록", stopped: "중단 기록", complete: "완료 기록", completed: "완료 기록", failed: "오류 기록", migrated: "이관 완료", restored_stage: "복원 완료", unknown: "상태 미확인"};
  $("status").textContent = s.process_active ? "진행 중" : s.demo ? "예시" : statuses[s.status] || s.status;
  $("status").dataset.status = s.process_active ? "running" : s.status;
  options($("stage"), [["", "모든 단계"], ...s.stages.map(v => [v.name, `${contextFmt(v.sequence_length)} · ${v.name}`])], "");
  options($("group"), s.groups.length ? s.groups.map(g => [g, g]) : [["ko", "ko · 평가 대기"]], s.groups.includes("ko") ? "ko" : s.groups[0]);
  options($("group-context"), s.contexts.map(c => [c, contextFmt(c)]), "4096");
  $("stages").replaceChildren();
  for (const stage of s.stages) {
    const item = document.createElement("div"); item.className = `stage-item${stage.current ? " current" : ""}`;
    const head = document.createElement("div"); head.className = "stage-label";
    const title = document.createElement("strong"); title.textContent = `${contextFmt(stage.sequence_length)} · ${stage.name}`;
    const value = document.createElement("span"); value.textContent = `${(stage.completed_updates / Math.max(1, stage.updates) * 100).toFixed(1)}%`;
    head.append(title, value);
    const line = document.createElement("div"); line.className = "stage-line";
    const fill = document.createElement("div"); fill.style.width = `${Math.min(100, stage.completed_updates / Math.max(1, stage.updates) * 100)}%`; line.append(fill);
    const detail = document.createElement("div"); detail.className = "stage-meta";
    detail.textContent = `${fmt(stage.completed_updates)} / ${fmt(stage.updates)} updates · ${stage.rope_type || "RoPE 미기록"}`;
    item.append(head, line, detail); $("stages").append(item);
  }
  if (!s.stages.length) $("stages").textContent = "이 실행에는 단계별 계획이 기록되어 있지 않습니다.";
  const current = s.stages.find(v => v.current);
  $("stage-detail").textContent = current ? `${current.name} · MB ${current.long_micro_batch_size ?? "—"} × Acc ${current.gradient_accumulation_steps ?? "—"} · Checkpointing ${current.activation_checkpointing === true ? "ON" : current.activation_checkpointing === false ? "OFF" : "미기록"}` : "저장된 실행 계획 기준";
  $("range-label").textContent = state.start !== null ? `${tickFmt(state.start)} – ${tickFmt(state.end)}` : "전체 구간";
  updateFreshness();
  $("checkpoint-details").replaceChildren();
  const detailRows = [["저장된 trainer 상태", statuses[s.status] || s.status], ["최근 checkpoint 기록", present(s.checkpoint.step) ? `Step ${fmt(s.checkpoint.step)}` : "미기록"],
    ["전체 / 그룹 평가 간격", `${fmt(s.eval_interval)} / ${fmt(s.group_eval_interval)} updates`],
    ["정기 checkpoint 간격", `${fmt(s.checkpoint_interval)} updates`], ["유효 배치", `${fmt(s.tokens_per_update)} tokens/update`],
    ["현재 프로세스 경과 시간", `${duration(latest.elapsed_seconds)} (재개 시 초기화)`]];
  for (const [key, value] of detailRows) {
    const row = document.createElement("div"), term = document.createElement("dt"), desc = document.createElement("dd");
    term.textContent = key; desc.textContent = value; row.append(term, desc); $("checkpoint-details").append(row);
  }
  $("archives").replaceChildren();
  if (!s.stage_checkpoints.length) $("archives").textContent = "단계 진입점 checkpoint 기록이 아직 없습니다.";
  for (const archive of s.stage_checkpoints) {
    const item = document.createElement("div"); item.className = "archive-item";
    const title = document.createElement("strong"); title.textContent = archive.stage;
    item.append(title, document.createTextNode(` 진입점 · Step ${fmt(archive.step)}`)); $("archives").append(item);
  }
  $("last-error").textContent = s.last_error; $("last-error").hidden = !s.last_error;
}

function updateFreshness() {
  const modified = state.snapshot?.last_log_unix;
  if (!modified) { $("freshness").textContent = "로그 파일 대기"; return; }
  const date = new Date(modified * 1000).toLocaleString("ko-KR");
  $("freshness").textContent = `마지막 로그 갱신 ${duration(Date.now() / 1000 - modified)} 전 · ${date}`;
  $("freshness").title = "갱신 간격만으로 프로세스 생존을 판정하지 않습니다. 평가·저장·컴파일 중에는 기록이 뜸할 수 있습니다.";
}
function renderTable(rows) {
  $("group-table").replaceChildren();
  if (!rows.length) {
    const tr = document.createElement("tr"), td = document.createElement("td");
    td.colSpan = 6; td.className = "empty-cell"; td.textContent = "해당 조건의 그룹별 평가가 아직 없습니다.";
    tr.append(td); $("group-table").append(tr); return;
  }
  for (const row of rows) {
    const tr = document.createElement("tr");
    const values = [row.group, row.stage, lossFmt(row.loss), present(row.delta) ? `${row.delta > 0 ? "+" : ""}${row.delta.toFixed(4)}` : "—", fmt(row.step), fmt(row.tokens)];
    values.forEach((value, i) => {
      const td = document.createElement("td"); td.textContent = value;
      if (i >= 2) td.className = "numeric";
      if (i === 3 && present(row.delta)) td.classList.add(row.delta < 0 ? "delta-down" : "delta-up");
      tr.append(td);
    }); $("group-table").append(tr);
  }
}
async function renderTab(signal, epoch) {
  const tasks = [];
  const chart = (id, metric, extra = {}, appearance = {}, settings = {}) => {
    tasks.push(series(metric, extra, signal).then(data => {
      if (epoch === state.epoch) setChart(id, curves(data, appearance), {title: metric, ...settings});
    }));
  };
  if (state.tab === "overview") {
    chart("chart-train", "loss", {smooth: $("smooth").value}, {smooth: $("smooth").value !== "0"});
    chart("chart-validation", "loss", {subset: "validation", context: 4096});
    chart("chart-long", "loss", {subset: "validation", context: $("long-context").value});
    chart("chart-speed", "train_tokens_per_second");
  } else if (state.tab === "quality") {
    const context = $("group-context").value, group = $("group").value;
    $("group-title").textContent = `${group} · ${contextFmt(Number(context))} Validation loss`;
    chart("chart-group", "loss", {subset: "validation", context, group});
    const params = new URLSearchParams({context}); if ($("stage").value) params.set("stage", $("stage").value);
    tasks.push(api(`/api/runs/${state.run}/groups?${params}`, signal).then(data => { if (epoch === state.epoch) renderTable(data.groups); }));
  } else {
    const colors = palette();
    const specs = [["base_lr", "base LR"], ...(state.snapshot.latest_train.parameter_group_lrs || []).map((_, i) => [`parameter_group_lr_${i}`, `group ${i} LR`])];
    tasks.push(Promise.all(specs.map(([metric, label], i) => series(metric, {}, signal).then(data => curves(data, {label, color: colors[i % 4]}))))
      .then(data => { if (epoch === state.epoch) setChart("chart-lr", data.flat(), {title: "Learning rate"}); }));
    chart("chart-grad", "grad_norm_before_clip", {}, {}, {threshold: state.snapshot.max_grad_norm});
    tasks.push(Promise.all([["sink_logit_min", "최솟값"], ["sink_logit_max", "최댓값"]].map(([metric, label], i) =>
      series(metric, {}, signal).then(data => curves(data, {label, color: colors[i]}))))
      .then(data => { if (epoch === state.epoch) setChart("chart-sink", data.flat(), {title: "Sink logit"}); }));
    chart("chart-sink-grad", "sink_grad_norm_after_clip");
    tasks.push(Promise.all([["peak_allocated_bytes", "Allocated"], ["peak_reserved_bytes", "Reserved"]].map(([metric, label], i) =>
      series(metric, {}, signal).then(data => curves(data, {label, color: colors[i], scale: 1e-9}))))
      .then(data => { if (epoch === state.epoch) setChart("chart-memory", data.flat(), {title: "Peak GPU memory (GB)"}); }));
  }
  await Promise.all(tasks);
}

async function refresh() {
  state.controller?.abort();
  const controller = new AbortController(), epoch = ++state.epoch;
  state.controller = controller; state.loading = true; $("refresh").disabled = true;
  try {
    const catalog = await api("/api/runs", controller.signal);
    if (epoch !== state.epoch) return;
    $("demo-badge").hidden = !catalog.demo;
    const current = catalog.runs[0];
    if ((current?.id || "") !== state.run) {
      state.run = current?.id || "";
      clearRunView();
    }
    $("empty").hidden = !!state.run; $("dashboard").hidden = !state.run;
    // Legacy ?run= links cannot select a historical run.
    if (location.search) history.replaceState(null, "", location.pathname);
    if (!state.run) {
      state.snapshot = null; notice("");
      $("empty-title").textContent = catalog.detection === "unavailable" ? "현재 학습 상태를 확인할 수 없습니다." : "현재 진행 중인 학습이 없습니다.";
      $("empty-description").textContent = catalog.detection === "unavailable"
        ? "학습과 같은 서버·컨테이너에서 모니터를 실행하고 프로세스 조회 권한을 확인해 주세요."
        : "학습이 시작되면 자동으로 연결합니다. 중단되거나 완료된 실행의 과거 기록은 표시하지 않습니다.";
      return;
    }
    const snapshot = await api(`/api/runs/${encodeURIComponent(state.run)}`, controller.signal);
    if (epoch !== state.epoch) return;
    if (state.loadedRun !== state.run) {
      const extended = snapshot.contexts.filter(c => c > 4096);
      if (extended.length) $("long-context").value = String(Math.max(...extended));
      state.loadedRun = state.run;
    }
    state.snapshot = snapshot; renderSummary(snapshot);
    const messages = [];
    if (catalog.active_count > 1) messages.push("진행 중인 학습 중 가장 최근에 시작한 실행을 자동으로 표시합니다.");
    if (snapshot.invalid_lines) messages.push(`손상되거나 너무 긴 로그 ${fmt(snapshot.invalid_lines)}개를 건너뛰었습니다. 정상 기록은 계속 표시합니다.`);
    notice(messages.join("\n"));
    await renderTab(controller.signal, epoch);
  } catch (error) {
    if (error.status === 404 && epoch === state.epoch) {
      state.run = ""; clearRunView(); $("dashboard").hidden = true; $("empty").hidden = false;
      $("empty-title").textContent = "학습 종료 또는 실행 전환을 확인하고 있습니다.";
      $("empty-description").textContent = "다음 갱신에서 현재 진행 중인 학습에 자동으로 연결합니다.";
      notice(""); return;
    }
    if (error.name !== "AbortError" && epoch === state.epoch) notice(`${error.message} · 마지막으로 읽은 화면을 유지합니다. 서버 실행 상태와 로그 읽기 권한을 확인해 주세요.`);
  } finally {
    if (epoch === state.epoch) { state.loading = false; $("refresh").disabled = false; }
  }
}
function resetRange() { state.start = null; state.end = null; refresh(); }
function clearRunView() {
  state.start = null; state.end = null; state.charts.clear(); state.snapshot = null; state.loadedRun = null;
  $("stage").value = "";
  for (const container of document.querySelectorAll(".chart")) {
    const pending = document.createElement("div"); pending.className = "chart-empty";
    pending.textContent = "현재 학습의 기록을 불러오는 중…"; container.replaceChildren(pending);
  }
  $("group-table").replaceChildren();
}
for (const id of ["stage", "long-context", "group-context", "group", "smooth"]) $(id).addEventListener("change", refresh);
$("axis").addEventListener("change", resetRange);
$("refresh").addEventListener("click", refresh);
$("reset-range").addEventListener("click", resetRange);
for (const tab of document.querySelectorAll("[data-tab]")) tab.addEventListener("click", () => {
  state.tab = tab.dataset.tab;
  for (const button of document.querySelectorAll("[data-tab]")) {
    const selected = button === tab; button.classList.toggle("active", selected); button.setAttribute("aria-selected", selected);
    $(button.dataset.tab).hidden = !selected;
  } refresh();
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", refresh);
let lastPoll = Date.now(), resizeTimer;
$("interval").addEventListener("change", () => { lastPoll = Date.now(); });
setInterval(() => {
  updateFreshness();
  const interval = Number($("interval").value) * 1000;
  if (!document.hidden && interval && Date.now() - lastPoll >= interval && !state.loading) { lastPoll = Date.now(); refresh(); }
}, 1000);
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer); resizeTimer = setTimeout(() => {
    for (const [id, chart] of state.charts) if (!$(id).closest("[role=tabpanel]")?.hidden) drawChart($(id), chart.data, chart.settings);
  }, 120);
});
refresh();
