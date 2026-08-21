"use strict";

const ACTION_NAMES = {
  idle_other: "空闲 / 其他",
  inspect: "检查",
  pick_grasp: "抓取",
  place_put: "放置",
  move_approach: "移动 / 接近",
  hold: "保持",
  align_position: "对齐 / 定位",
  insert_plug_fit: "插入 / 装配",
  attach_assemble: "连接 / 组装",
  detach_remove_pull: "拆卸 / 移除",
  tighten_screw: "拧紧螺钉",
  loosen_unscrew: "松开螺钉",
  rotate_flip: "旋转 / 翻转",
  slide_push: "滑动 / 推动",
};

const ERROR_NAMES = {
  none: "无",
  omitted_step: "步骤遗漏",
  wrong_order: "顺序错误",
  wrong_object_or_tool: "工件或工具错误",
  wrong_position_or_orientation: "位置或方向错误",
  incomplete_step: "步骤未完成",
  unnecessary_or_repeated: "多余或重复步骤",
  correction: "纠正动作",
};

const STATUS_NAMES = {
  created: "待机",
  starting: "启动中",
  running: "检测中",
  stopping: "停止中",
  stopped: "已停止",
  ended: "视频结束",
  failed: "运行失败",
  draft: "草稿",
  validating: "校验中",
  ready: "校验通过",
  frozen: "已冻结",
  archived: "已归档",
  invalid: "校验失败",
  queued: "排队中",
  preparing: "准备中",
  evaluating: "评估中",
  succeeded: "已完成",
  cancelled: "已取消",
  candidate: "候选",
  validated: "已验证",
  staging: "预发布",
  production: "生产",
  pending: "等待部署",
  warming: "预热中",
  active: "已激活",
  rolled_back: "已回滚",
  uploaded: "已上传",
  probing: "探测中",
  probed: "可用",
};

const VIEW_META = {
  overview: "运行总览",
  data: "数据中心",
  training: "训练任务",
  models: "模型仓库",
  deployments: "部署管理",
  live: "实时检测",
};

const state = {
  system: null,
  sop: null,
  session: null,
  events: [],
  eventSeqs: new Set(),
  socket: null,
  reconnectTimer: null,
  pollTimer: null,
  platformPollTimer: null,
  sourceMode: "demo",
  activeView: "overview",
  dataTab: "assets",
  projects: [],
  projectId: "",
  assets: [],
  datasets: [],
  runs: [],
  models: [],
  deployments: [],
  selectedRunId: "",
  selectedRun: null,
  availability: {},
};

const byId = (id) => document.getElementById(id);

class ApiError extends Error {
  constructor(message, status, code = "request_failed") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `请求失败 (${response.status})`;
    let code = "request_failed";
    try {
      const body = await response.json();
      message = body.error?.message || body.detail || message;
      code = body.error?.code || code;
    } catch (_) {
      // The status code remains the useful fallback.
    }
    throw new ApiError(message, response.status, code);
  }
  if (response.status === 204) return null;
  return response.json();
}

async function optionalApi(path, options = {}) {
  try {
    return { ok: true, data: await api(path, options), error: null };
  } catch (error) {
    return { ok: false, data: null, error };
  }
}

function listItems(payload) {
  if (Array.isArray(payload)) return payload;
  return Array.isArray(payload?.items) ? payload.items : [];
}

function itemId(item, ...keys) {
  for (const key of keys) {
    if (item?.[key] != null) return String(item[key]);
  }
  return "";
}

function itemStatus(item) {
  return String(item?.status || item?.lifecycle_state || item?.state || "unknown");
}

function shortId(value) {
  const text = String(value || "--");
  return text.length > 12 ? `${text.slice(0, 8)}…` : text;
}

function formatAction(value) {
  return ACTION_NAMES[value] || value || "--";
}

function formatError(value) {
  return ERROR_NAMES[value] || value || "无";
}

function formatStatus(value) {
  return STATUS_NAMES[value] || value || "未知";
}

function percent(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${Math.round(number * 100)}%` : "--";
}

function normalizeProgress(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return 0;
  return Math.max(0, Math.min(1, number > 1 ? number / 100 : number));
}

function formatBytes(value) {
  const bytes = Number(value);
  if (!Number.isFinite(bytes) || bytes < 0) return "--";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let size = bytes / 1024;
  let unit = 0;
  while (size >= 1024 && unit < units.length - 1) {
    size /= 1024;
    unit += 1;
  }
  return `${size.toFixed(size >= 10 ? 1 : 2)} ${units[unit]}`;
}

function formatDate(value) {
  if (!value) return "--";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN", { hour12: false });
}

function timestampOf(item) {
  const value = item?.updated_at || item?.activated_at || item?.created_at || "";
  const timestamp = Date.parse(value);
  return Number.isFinite(timestamp) ? timestamp : 0;
}

function projectPath(path) {
  if (!state.projectId) return path;
  const joiner = path.includes("?") ? "&" : "?";
  return `${path}${joiner}project_id=${encodeURIComponent(state.projectId)}`;
}

function makeElement(tag, className = "", text = "") {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== "") element.textContent = text;
  return element;
}

function makeStatusBadge(status) {
  const badge = makeElement("span", "status-badge", formatStatus(status));
  badge.dataset.status = status;
  return badge;
}

function makeActionButton(label, action, id, tone = "secondary", title = "") {
  const button = makeElement("button", `button button-${tone} button-small`, label);
  button.type = "button";
  button.dataset.action = action;
  button.dataset.id = id;
  if (title) button.title = title;
  return button;
}

function setTableMessage(tableId, columns, message, kind = "empty") {
  const body = byId(tableId);
  body.replaceChildren();
  const row = makeElement("tr", `${kind}-row`);
  const cell = makeElement("td", "", message);
  cell.colSpan = columns;
  row.append(cell);
  body.append(row);
}

function showNotice(title, message, tone = "warning") {
  byId("notice-title").textContent = title;
  byId("notice-message").textContent = message;
  byId("notice").dataset.tone = tone;
  byId("notice").classList.remove("hidden");
}

function hideNotice() {
  byId("notice").classList.add("hidden");
}

function setFeedback(elementId, message, tone = "") {
  const element = byId(elementId);
  element.textContent = message;
  element.dataset.tone = tone;
}

function setHealth(elementId, label, tone) {
  const element = byId(elementId);
  if (!element) return;
  element.dataset.tone = tone;
  const labelElement = element.querySelector("span");
  if (labelElement) labelElement.textContent = label;
}

function setSourceMode(mode) {
  state.sourceMode = mode;
  byId("demo-field").classList.toggle("hidden", mode !== "demo");
  byId("upload-field").classList.toggle("hidden", mode !== "upload");
  byId("rtsp-field").classList.toggle("hidden", mode !== "rtsp");
}

function renderSystem() {
  if (!state.system) return;
  const service = state.system.service || {};
  const model = state.system.model || {};
  const serviceName = service.name || "SOP Platform";
  const version = service.version ? ` · v${service.version}` : "";
  byId("service-version").textContent = `${serviceName}${version}`;
  setHealth("service-health", service.ready === false ? "服务未就绪" : "服务正常", service.ready === false ? "error" : "ok");
  const modelLabel = model.backbone || model.model_version || "模型";
  setHealth(
    "model-health",
    model.demo_quality ? `${modelLabel} 演示模型` : `${modelLabel} 就绪`,
    model.demo_quality ? "warning" : "ok",
  );
  byId("metric-device").textContent = `设备 ${model.device || "--"}`;
  byId("demo-watermark").classList.toggle("hidden", !model.demo_quality);
  if (model.demo_quality) {
    showNotice("演示模型", "当前 smoke checkpoint 仅用于验证服务链路，请替换为真实数据训练的模型后再评估准确率。");
  }
}

function switchView(view, updateHash = true) {
  const nextView = Object.hasOwn(VIEW_META, view) ? view : "overview";
  state.activeView = nextView;
  document.querySelectorAll("[data-view]").forEach((panel) => {
    const active = panel.dataset.view === nextView;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
  document.querySelectorAll("[data-view-target]").forEach((button) => {
    const active = button.dataset.viewTarget === nextView;
    button.classList.toggle("is-active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  byId("page-title").textContent = VIEW_META[nextView];
  document.title = `${VIEW_META[nextView]} · SOP 智能作业平台`;
  closeSidebar();
  if (updateHash && window.location.hash !== `#${nextView}`) {
    window.history.replaceState(null, "", `#${nextView}`);
  }
  refreshCurrentView();
  configurePlatformPolling();
}

function openSidebar() {
  byId("sidebar").classList.add("is-open");
  byId("sidebar-scrim").hidden = false;
}

function closeSidebar() {
  byId("sidebar").classList.remove("is-open");
  byId("sidebar-scrim").hidden = true;
}

function switchDataTab(tab) {
  state.dataTab = tab === "datasets" ? "datasets" : "assets";
  document.querySelectorAll("[data-data-tab]").forEach((button) => {
    const active = button.dataset.dataTab === state.dataTab;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll("[data-data-panel]").forEach((panel) => {
    const active = panel.dataset.dataPanel === state.dataTab;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
  if (state.dataTab === "assets") loadAssets();
  else loadDatasets();
}

async function loadProjects() {
  const result = await optionalApi("/api/v1/projects");
  state.availability.projects = result.ok;
  const select = byId("project-select");
  select.replaceChildren();
  if (!result.ok) {
    const option = makeElement("option", "", "默认监控项目");
    option.value = "";
    select.append(option);
    state.projectId = "";
    return;
  }
  state.projects = listItems(result.data);
  if (!state.projects.length) {
    const option = makeElement("option", "", "暂无项目");
    option.value = "";
    select.append(option);
    state.projectId = "";
    return;
  }
  let savedProject = "";
  try {
    savedProject = window.localStorage.getItem("sop-project-id") || "";
  } catch (_) {
    // Local storage is optional in restricted browser contexts.
  }
  state.projects.forEach((project) => {
    const id = itemId(project, "project_id", "id");
    const option = makeElement("option", "", project.name || `项目 ${shortId(id)}`);
    option.value = id;
    select.append(option);
  });
  const availableIds = new Set(state.projects.map((project) => itemId(project, "project_id", "id")));
  state.projectId = availableIds.has(savedProject)
    ? savedProject
    : itemId(state.projects[0], "project_id", "id");
  select.value = state.projectId;
}

async function loadAssets(showLoading = true) {
  const projectId = state.projectId;
  if (showLoading) setTableMessage("asset-table", 5, "正在读取视频资产", "loading");
  const result = await optionalApi(projectPath("/api/v1/assets"));
  if (projectId !== state.projectId) return;
  state.availability.assets = result.ok;
  if (!result.ok) {
    state.assets = [];
    byId("asset-count").textContent = "资产接口不可用";
    setTableMessage("asset-table", 5, result.error.message, "error");
    return;
  }
  state.assets = listItems(result.data);
  renderAssets();
}

function renderAssets() {
  const body = byId("asset-table");
  body.replaceChildren();
  byId("asset-count").textContent = `${state.assets.length} 个资产`;
  if (!state.assets.length) {
    setTableMessage("asset-table", 5, "尚未上传训练视频");
    updateAssetSelector();
    return;
  }
  state.assets.forEach((asset) => {
    const row = document.createElement("tr");
    const name = asset.original_filename || asset.file_name || asset.name || `资产 ${shortId(itemId(asset, "asset_id", "id"))}`;
    const fileCell = document.createElement("td");
    fileCell.append(makeElement("strong", "table-primary", name));
    fileCell.append(makeElement("small", "table-secondary", shortId(itemId(asset, "asset_id", "id"))));
    const sizeCell = makeElement("td", "mono", formatBytes(asset.byte_size ?? asset.size_bytes ?? asset.size));
    const probeCell = document.createElement("td");
    probeCell.append(makeStatusBadge(asset.probe_status || asset.status || "uploaded"));
    const digestCell = makeElement("td", "mono", shortId(asset.sha256 || asset.digest));
    digestCell.title = asset.sha256 || asset.digest || "";
    const dateCell = makeElement("td", "", formatDate(asset.created_at));
    row.append(fileCell, sizeCell, probeCell, digestCell, dateCell);
    body.append(row);
  });
  updateAssetSelector();
}

function updateAssetSelector() {
  const select = byId("dataset-assets");
  const selected = new Set([...select.selectedOptions].map((option) => option.value));
  select.replaceChildren();
  if (!state.assets.length) {
    const option = makeElement("option", "", "暂无可关联资产");
    option.value = "";
    option.disabled = true;
    select.append(option);
    return;
  }
  state.assets.forEach((asset) => {
    const id = itemId(asset, "asset_id", "id");
    const option = makeElement("option", "", asset.original_name || asset.original_filename || asset.name || shortId(id));
    option.value = id;
    option.selected = selected.has(id);
    select.append(option);
  });
}

function splitSummary(dataset) {
  const source = dataset.split_counts || dataset.splits || dataset.validation_report?.split_counts || dataset.validation?.splits || {};
  const train = source.train ?? source.training;
  const validation = source.validation ?? source.val;
  const test = source.test;
  if ([train, validation, test].every((value) => value == null)) return "--";
  return `训 ${train ?? 0} / 验 ${validation ?? 0} / 测 ${test ?? 0}`;
}

function validationSummary(dataset) {
  const report = dataset.validation_report || dataset.validation || {};
  const errors = report.error_count ?? report.errors?.length;
  const warnings = report.warning_count ?? report.warnings?.length;
  if (errors == null && warnings == null) return "尚未校验";
  return `${errors || 0} 错误 · ${warnings || 0} 警告`;
}

async function loadDatasets(showLoading = true) {
  const projectId = state.projectId;
  if (showLoading) setTableMessage("dataset-table", 6, "正在读取数据集", "loading");
  const result = await optionalApi(projectPath("/api/v1/datasets"));
  if (projectId !== state.projectId) return;
  state.availability.datasets = result.ok;
  if (!result.ok) {
    state.datasets = [];
    byId("dataset-count").textContent = "数据集接口不可用";
    setTableMessage("dataset-table", 6, result.error.message, "error");
    updateDatasetSelectors();
    return;
  }
  state.datasets = listItems(result.data);
  renderDatasets();
  updateDatasetSelectors();
}

function renderDatasets() {
  const body = byId("dataset-table");
  body.replaceChildren();
  byId("dataset-count").textContent = `${state.datasets.length} 个版本`;
  if (!state.datasets.length) {
    setTableMessage("dataset-table", 6, "暂无数据集版本，请先新建草稿");
    return;
  }
  state.datasets.forEach((dataset) => {
    const id = itemId(dataset, "dataset_version_id", "dataset_id", "id");
    const status = itemStatus(dataset);
    const row = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.append(makeElement("strong", "table-primary", dataset.name || `数据集 ${shortId(id)}`));
    nameCell.append(makeElement("small", "table-secondary mono", dataset.version ? `v${dataset.version}` : shortId(id)));
    const statusCell = document.createElement("td");
    statusCell.append(makeStatusBadge(status));
    const splitCell = makeElement("td", "", splitSummary(dataset));
    const validationCell = makeElement("td", "", validationSummary(dataset));
    const dateCell = makeElement("td", "", formatDate(dataset.created_at));
    const actionCell = makeElement("td", "row-actions");
    if (["draft", "invalid", "ready"].includes(status)) {
      actionCell.append(makeActionButton("校验", "validate-dataset", id));
    }
    if (["ready", "validated"].includes(status)) {
      actionCell.append(makeActionButton("冻结", "freeze-dataset", id, "primary"));
    }
    if (!actionCell.children.length) actionCell.textContent = "--";
    row.append(nameCell, statusCell, splitCell, validationCell, dateCell, actionCell);
    body.append(row);
  });
}

function updateDatasetSelectors() {
  const annotationSelect = byId("annotation-dataset");
  const trainingSelect = byId("training-dataset");
  const selectedAnnotation = annotationSelect.value;
  const selectedTraining = trainingSelect.value;
  annotationSelect.replaceChildren(makeElement("option", "", "选择草稿数据集"));
  annotationSelect.firstElementChild.value = "";
  trainingSelect.replaceChildren(makeElement("option", "", "选择已冻结数据集"));
  trainingSelect.firstElementChild.value = "";
  state.datasets.forEach((dataset) => {
    const id = itemId(dataset, "dataset_version_id", "dataset_id", "id");
    const label = dataset.name || `数据集 ${shortId(id)}`;
    const status = itemStatus(dataset);
    if (["draft", "invalid", "ready"].includes(status)) {
      const option = makeElement("option", "", label);
      option.value = id;
      annotationSelect.append(option);
    }
    if (status === "frozen") {
      const option = makeElement("option", "", label);
      option.value = id;
      trainingSelect.append(option);
    }
  });
  if ([...annotationSelect.options].some((option) => option.value === selectedAnnotation)) {
    annotationSelect.value = selectedAnnotation;
  }
  if ([...trainingSelect.options].some((option) => option.value === selectedTraining)) {
    trainingSelect.value = selectedTraining;
  }
}

async function loadRuns(showLoading = true) {
  const projectId = state.projectId;
  if (showLoading) setTableMessage("run-table", 5, "正在读取训练任务", "loading");
  const result = await optionalApi(projectPath("/api/v1/training-runs"));
  if (projectId !== state.projectId) return;
  state.availability.runs = result.ok;
  if (!result.ok) {
    state.runs = [];
    byId("run-count").textContent = "训练接口不可用";
    setTableMessage("run-table", 5, result.error.message, "error");
    return;
  }
  state.runs = listItems(result.data).slice().sort((a, b) => timestampOf(b) - timestampOf(a));
  renderRuns();
  if (state.selectedRunId) {
    const current = state.runs.find((run) => itemId(run, "training_run_id", "run_id", "id") === state.selectedRunId);
    if (current) {
      state.selectedRun = current;
      renderRunDetail();
      loadRunEvents(state.selectedRunId);
    }
  }
}

function runDisplayName(run) {
  const id = itemId(run, "training_run_id", "run_id", "id");
  return run.name || run.display_name || `训练 ${shortId(id)}`;
}

function renderRuns() {
  const body = byId("run-table");
  body.replaceChildren();
  byId("run-count").textContent = `${state.runs.length} 个任务`;
  if (!state.runs.length) {
    setTableMessage("run-table", 5, "暂无训练任务，请从已冻结数据集提交训练");
    return;
  }
  state.runs.forEach((run) => {
    const id = itemId(run, "training_run_id", "run_id", "id");
    const row = document.createElement("tr");
    row.dataset.id = id;
    row.classList.toggle("is-selected", id === state.selectedRunId);
    const nameCell = document.createElement("td");
    const choose = makeElement("button", "table-link", runDisplayName(run));
    choose.type = "button";
    choose.dataset.action = "select-run";
    choose.dataset.id = id;
    nameCell.append(choose, makeElement("small", "table-secondary mono", shortId(id)));
    const datasetCell = makeElement("td", "", run.dataset_name || shortId(run.dataset_version_id || run.dataset_id));
    const statusCell = document.createElement("td");
    statusCell.append(makeStatusBadge(itemStatus(run)));
    const progress = normalizeProgress(run.progress);
    const progressCell = document.createElement("td");
    const mini = makeElement("div", "mini-progress");
    const bar = document.createElement("i");
    bar.style.width = `${Math.round(progress * 100)}%`;
    mini.append(bar);
    progressCell.append(mini, makeElement("small", "progress-value", `${Math.round(progress * 100)}%`));
    const dateCell = makeElement("td", "", formatDate(run.updated_at || run.created_at));
    row.append(nameCell, datasetCell, statusCell, progressCell, dateCell);
    body.append(row);
  });
}

function detailField(term, description) {
  const wrapper = document.createElement("div");
  wrapper.append(makeElement("dt", "", term), makeElement("dd", "", description || "--"));
  return wrapper;
}

function renderRunDetail() {
  const run = state.selectedRun;
  byId("run-detail-empty").hidden = Boolean(run);
  byId("run-detail").hidden = !run;
  if (!run) {
    byId("cancel-run").hidden = true;
    return;
  }
  byId("run-detail-title").textContent = runDisplayName(run);
  const progress = normalizeProgress(run.progress);
  byId("run-progress-label").textContent = `${Math.round(progress * 100)}%`;
  byId("run-progress-bar").style.width = `${Math.round(progress * 100)}%`;
  const grid = byId("run-detail-grid");
  grid.replaceChildren(
    detailField("状态", formatStatus(itemStatus(run))),
    detailField("数据集", run.dataset_name || shortId(run.dataset_version_id || run.dataset_id)),
    detailField("随机种子", String(run.random_seed ?? run.seed ?? "--")),
    detailField("开始时间", formatDate(run.started_at)),
    detailField("结束时间", formatDate(run.finished_at || run.completed_at)),
    detailField("失败原因", run.failure_detail || run.error_message || "无"),
  );
  const cancellable = ["queued", "preparing", "running", "evaluating"].includes(itemStatus(run));
  byId("cancel-run").hidden = !cancellable;
  const logs = run.logs || run.log_tail || [];
  if (Array.isArray(logs) && logs.length) {
    byId("run-log").textContent = logs.map((line) => typeof line === "string" ? line : line.message || JSON.stringify(line)).join("\n");
  } else if (typeof logs === "string" && logs) {
    byId("run-log").textContent = logs;
  } else {
    byId("run-log").textContent = "等待日志";
  }
}

function eventLogLine(event) {
  if (typeof event === "string") return event;
  const time = event.emitted_at || event.created_at || event.timestamp;
  const prefix = time ? `[${formatDate(time)}] ` : "";
  const message = event.message || event.text || event.payload?.message || event.payload?.log;
  if (message) return `${prefix}${message}`;
  if (event.kind || event.status) return `${prefix}${event.kind || event.status}`;
  return `${prefix}${JSON.stringify(event)}`;
}

async function loadRunEvents(runId) {
  if (!runId || runId !== state.selectedRunId) return;
  const result = await optionalApi(`/api/v1/training-runs/${encodeURIComponent(runId)}/events`);
  if (runId !== state.selectedRunId || !result.ok) return;
  const events = listItems(result.data);
  if (events.length) {
    byId("run-log").textContent = events.map(eventLogLine).join("\n");
    byId("run-log").scrollTop = byId("run-log").scrollHeight;
  }
}

async function selectRun(runId) {
  state.selectedRunId = runId;
  state.selectedRun = state.runs.find((run) => itemId(run, "training_run_id", "run_id", "id") === runId) || null;
  renderRuns();
  renderRunDetail();
  const result = await optionalApi(`/api/v1/training-runs/${encodeURIComponent(runId)}`);
  if (result.ok && runId === state.selectedRunId) {
    state.selectedRun = result.data;
    renderRunDetail();
  }
  await loadRunEvents(runId);
}

function metricSummary(model) {
  const metrics = model.metrics || {};
  const value = metrics.action_macro_f1 ?? metrics.macro_f1 ?? metrics.segment_f1;
  if (value == null) return "暂无指标";
  return `Macro-F1 ${percent(value)}`;
}

async function loadModels(showLoading = true) {
  const projectId = state.projectId;
  if (showLoading) setTableMessage("model-table", 7, "正在读取模型版本", "loading");
  const result = await optionalApi(projectPath("/api/v1/models"));
  if (projectId !== state.projectId) return;
  state.availability.models = result.ok;
  if (!result.ok) {
    state.models = [];
    setTableMessage("model-table", 7, result.error.message, "error");
    updateDeploySelector();
    return;
  }
  state.models = listItems(result.data).slice().sort((a, b) => timestampOf(b) - timestampOf(a));
  renderModels();
  updateDeploySelector();
  renderProduction();
}

function modelDisplayName(model) {
  const id = itemId(model, "model_version_id", "model_id", "id");
  return model.name || model.version || `模型 ${shortId(id)}`;
}

function renderModels() {
  const body = byId("model-table");
  body.replaceChildren();
  if (!state.models.length) {
    setTableMessage("model-table", 7, "暂无模型版本，成功训练后将自动注册候选模型");
    return;
  }
  state.models.forEach((model) => {
    const id = itemId(model, "model_version_id", "model_id", "id");
    const status = itemStatus(model);
    const row = document.createElement("tr");
    const modelCell = document.createElement("td");
    modelCell.append(makeElement("strong", "table-primary", modelDisplayName(model)));
    modelCell.append(makeElement("small", "table-secondary mono", shortId(id)));
    const runCell = makeElement("td", "mono", shortId(model.source_run_id || model.training_run_id));
    const datasetCell = makeElement("td", "mono", shortId(model.dataset_version_id || model.dataset_id));
    const metricCell = makeElement("td", "", metricSummary(model));
    const statusCell = document.createElement("td");
    statusCell.append(makeStatusBadge(status));
    const digest = model.checkpoint_sha256 || model.artifact_sha256 || model.sha256 || model.artifact_digest;
    const digestCell = makeElement("td", "mono", shortId(digest));
    digestCell.title = digest || "";
    const actionCell = makeElement("td", "row-actions");
    if (status === "candidate") actionCell.append(makeActionButton("验证", "validate-model", id));
    if (["validated", "staging"].includes(status)) actionCell.append(makeActionButton("部署", "deploy-model", id, "primary"));
    if (!actionCell.children.length) actionCell.textContent = "--";
    row.append(modelCell, runCell, datasetCell, metricCell, statusCell, digestCell, actionCell);
    body.append(row);
  });
}

function updateDeploySelector() {
  const select = byId("deploy-model");
  const selected = select.value;
  select.replaceChildren(makeElement("option", "", "选择模型版本"));
  select.firstElementChild.value = "";
  state.models
    .filter((model) => ["validated", "staging"].includes(itemStatus(model)))
    .forEach((model) => {
      const option = makeElement("option", "", modelDisplayName(model));
      option.value = itemId(model, "model_version_id", "model_id", "id");
      select.append(option);
    });
  if ([...select.options].some((option) => option.value === selected)) select.value = selected;
}

async function loadDeployments(showLoading = true) {
  const projectId = state.projectId;
  if (showLoading) setTableMessage("deployment-table", 6, "正在读取部署记录", "loading");
  const result = await optionalApi(projectPath("/api/v1/deployments"));
  if (projectId !== state.projectId) return;
  state.availability.deployments = result.ok;
  if (!result.ok) {
    state.deployments = [];
    byId("deployment-count").textContent = "部署接口不可用";
    setTableMessage("deployment-table", 6, result.error.message, "error");
    renderProduction();
    return;
  }
  state.deployments = listItems(result.data).slice().sort((a, b) => timestampOf(b) - timestampOf(a));
  renderDeployments();
  renderProduction();
}

function deploymentDisplayName(deployment) {
  const id = itemId(deployment, "deployment_id", "id");
  return deployment.name || `部署 ${shortId(id)}`;
}

function deploymentValidation(deployment) {
  const result = deployment.validation_output || deployment.validation || {};
  if (typeof result === "string") return result;
  if (result.message) return result.message;
  if (result.passed === true || result.ready === true) return "检查通过";
  if (result.passed === false || result.ready === false) return "检查失败";
  return deployment.failure_message || deployment.failure_detail || "--";
}

function renderDeployments() {
  const body = byId("deployment-table");
  body.replaceChildren();
  byId("deployment-count").textContent = `${state.deployments.length} 条记录`;
  if (!state.deployments.length) {
    setTableMessage("deployment-table", 6, "暂无部署记录");
    return;
  }
  state.deployments.forEach((deployment) => {
    const id = itemId(deployment, "deployment_id", "id");
    const status = itemStatus(deployment);
    const row = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.append(makeElement("strong", "table-primary", deploymentDisplayName(deployment)));
    nameCell.append(makeElement("small", "table-secondary mono", shortId(id)));
    const modelId = deployment.model_version_id || deployment.model_id;
    const model = state.models.find((candidate) => itemId(candidate, "model_version_id", "model_id", "id") === String(modelId));
    const modelCell = makeElement("td", "", model ? modelDisplayName(model) : shortId(modelId));
    const statusCell = document.createElement("td");
    statusCell.append(makeStatusBadge(status));
    const validationCell = makeElement("td", "", deploymentValidation(deployment));
    const dateCell = makeElement("td", "", formatDate(deployment.activated_at || deployment.updated_at || deployment.created_at));
    const actionCell = makeElement("td", "row-actions");
    if (["active", "succeeded"].includes(status) && (deployment.previous_deployment_id || deployment.previous_model_version_id)) {
      actionCell.append(makeActionButton("回滚", "rollback-deployment", id, "danger"));
    } else {
      actionCell.textContent = "--";
    }
    row.append(nameCell, modelCell, statusCell, validationCell, dateCell, actionCell);
    body.append(row);
  });
}

function activeProductionModel() {
  const model = state.models.find((candidate) => itemStatus(candidate) === "production");
  if (model) return model;
  const deployment = state.deployments.find((candidate) => itemStatus(candidate) === "active");
  if (!deployment) return null;
  const modelId = String(deployment.model_version_id || deployment.model_id || "");
  return state.models.find((candidate) => itemId(candidate, "model_version_id", "model_id", "id") === modelId) || {
    model_version_id: modelId,
    name: deployment.model_name,
  };
}

function renderProduction() {
  const model = activeProductionModel();
  if (!model) {
    byId("production-model").textContent = "尚未部署";
    byId("production-meta").textContent = "部署已验证模型后，新监控会话将绑定该版本";
    byId("live-model-binding").textContent = "当前未激活平台模型";
    return;
  }
  const id = itemId(model, "model_version_id", "model_id", "id");
  byId("production-model").textContent = modelDisplayName(model);
  byId("production-meta").textContent = `版本 ${shortId(id)} · 新会话自动绑定`;
  byId("live-model-binding").textContent = `生产模型 · ${modelDisplayName(model)}`;
}

function componentStatus(value) {
  if (typeof value === "boolean") return { label: value ? "正常" : "异常", tone: value ? "ok" : "error" };
  if (typeof value === "string") {
    const good = ["ok", "ready", "healthy", "available", "connected"].includes(value.toLowerCase());
    const bad = ["error", "failed", "unhealthy", "unavailable", "disconnected"].includes(value.toLowerCase());
    return { label: good ? "正常" : bad ? "异常" : value, tone: good ? "ok" : bad ? "error" : "waiting" };
  }
  if (value && typeof value === "object") {
    const ready = value.ready ?? value.healthy ?? value.available ?? value.connected;
    const status = value.status || value.state;
    const resolved = ready == null ? componentStatus(status) : componentStatus(Boolean(ready));
    return { label: value.message || value.detail || resolved.label, tone: resolved.tone };
  }
  return { label: "未提供", tone: "waiting" };
}

function findComponent(source, keys) {
  for (const key of keys) {
    if (source?.[key] != null) return source[key];
  }
  return undefined;
}

async function loadHealth() {
  const [base, platformHealth] = await Promise.all([
    optionalApi("/health"),
    optionalApi("/api/v1/system/health"),
  ]);
  const detailed = platformHealth.ok ? platformHealth.data : base.data?.components || null;
  const source = detailed?.components || detailed?.checks || detailed || {};
  const gpuSource = findComponent(source, ["gpu", "accelerator", "cuda"]);
  const values = [
    componentStatus(base.ok ? (base.data.ready ?? base.data.status) : false),
    componentStatus(findComponent(source, ["database", "db", "postgres"])),
    componentStatus(findComponent(source, ["worker", "queue", "redis"])),
    componentStatus(findComponent(source, ["storage", "object_store", "artifacts"])),
    gpuSource && typeof gpuSource === "object" && gpuSource.available === false
      ? { label: "未配置", tone: "waiting" }
      : componentStatus(gpuSource),
  ];
  byId("health-list").querySelectorAll("dd").forEach((item, index) => {
    item.textContent = values[index].label;
    item.dataset.tone = values[index].tone;
  });
  const worker = values[2];
  setHealth("worker-health", worker.tone === "waiting" ? "任务队列未知" : `任务队列${worker.label}`, worker.tone);
  if (!base.ok) setHealth("service-health", "服务不可用", "error");
}

function renderActivity() {
  const rows = [
    ...state.runs.map((item) => ({ kind: "训练", name: runDisplayName(item), status: itemStatus(item), time: item.updated_at || item.created_at })),
    ...state.deployments.map((item) => ({ kind: "部署", name: deploymentDisplayName(item), status: itemStatus(item), time: item.updated_at || item.activated_at || item.created_at })),
  ].sort((a, b) => Date.parse(b.time || "") - Date.parse(a.time || "")).slice(0, 8);
  const body = byId("activity-table");
  body.replaceChildren();
  if (!rows.length) {
    setTableMessage("activity-table", 4, "暂无活动记录");
    return;
  }
  rows.forEach((activity) => {
    const row = document.createElement("tr");
    const statusCell = document.createElement("td");
    statusCell.append(makeStatusBadge(activity.status));
    row.append(
      makeElement("td", "", activity.kind),
      makeElement("td", "table-primary", activity.name),
      statusCell,
      makeElement("td", "", formatDate(activity.time)),
    );
    body.append(row);
  });
}

function renderOverview() {
  const frozen = state.datasets.filter((item) => itemStatus(item) === "frozen").length;
  const activeRuns = state.runs.filter((item) => ["queued", "preparing", "running", "evaluating"].includes(itemStatus(item))).length;
  const validatedModels = state.models.filter((item) => ["validated", "staging", "production"].includes(itemStatus(item))).length;
  const production = activeProductionModel();
  byId("summary-assets").textContent = state.availability.assets ? String(state.assets.length) : "--";
  byId("summary-assets-note").textContent = state.availability.assets ? "已持久化视频" : "接口暂不可用";
  byId("summary-datasets").textContent = state.availability.datasets ? String(state.datasets.length) : "--";
  byId("summary-datasets-note").textContent = state.availability.datasets ? `${frozen} 个已冻结` : "接口暂不可用";
  byId("summary-runs").textContent = state.availability.runs ? String(state.runs.length) : "--";
  byId("summary-runs-note").textContent = state.availability.runs ? `${activeRuns} 个进行中` : "接口暂不可用";
  byId("summary-models").textContent = state.availability.models ? String(state.models.length) : "--";
  byId("summary-models-note").textContent = state.availability.models ? `${validatedModels} 个已通过门禁` : "接口暂不可用";
  byId("summary-production").textContent = production ? modelDisplayName(production) : "未部署";
  byId("summary-production-note").textContent = production ? `版本 ${shortId(itemId(production, "model_version_id", "model_id", "id"))}` : "等待发布生产模型";
  const pipeline = byId("pipeline-status").children;
  pipeline[0].dataset.state = frozen ? "done" : state.datasets.length ? "current" : "waiting";
  pipeline[1].dataset.state = state.models.length ? "done" : activeRuns || state.runs.length ? "current" : "waiting";
  pipeline[2].dataset.state = validatedModels ? "done" : state.models.length ? "current" : "waiting";
  pipeline[3].dataset.state = production ? "done" : validatedModels ? "current" : "waiting";
  byId("overview-updated").textContent = `更新于 ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`;
  renderActivity();
  renderProduction();
}

async function loadOverview() {
  await Promise.all([
    loadAssets(false),
    loadDatasets(false),
    loadRuns(false),
    loadModels(false),
    loadDeployments(false),
    loadHealth(),
  ]);
  renderOverview();
}

async function refreshCurrentView() {
  if (state.activeView === "overview") await loadOverview();
  else if (state.activeView === "data") {
    if (state.dataTab === "assets") await loadAssets();
    else await loadDatasets();
  } else if (state.activeView === "training") {
    await Promise.all([loadDatasets(false), loadRuns()]);
  } else if (state.activeView === "models") {
    await loadModels();
  } else if (state.activeView === "deployments") {
    await Promise.all([loadModels(false), loadDeployments()]);
  } else if (state.activeView === "live") {
    renderSnapshot();
  }
}

function configurePlatformPolling() {
  clearInterval(state.platformPollTimer);
  if (!["training", "deployments"].includes(state.activeView)) return;
  state.platformPollTimer = setInterval(() => {
    if (state.activeView === "training") loadRuns(false);
    if (state.activeView === "deployments") loadDeployments(false);
  }, 4000);
}

async function uploadAsset(event) {
  event.preventDefault();
  const file = byId("asset-file").files[0];
  if (!file) return;
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  setFeedback("asset-upload-status", `正在上传 ${file.name}`);
  const body = new FormData();
  body.append("file", file);
  if (state.projectId) body.append("project_id", state.projectId);
  try {
    await api(projectPath("/api/v1/assets"), { method: "POST", body });
    event.currentTarget.reset();
    setFeedback("asset-upload-status", "上传完成，资产摘要已保存", "success");
    await loadAssets(false);
  } catch (error) {
    setFeedback("asset-upload-status", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function createDataset(event) {
  event.preventDefault();
  const name = byId("dataset-name").value.trim();
  if (!name) return;
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  setFeedback("dataset-create-status", "正在创建数据集");
  const assetIds = [...byId("dataset-assets").selectedOptions]
    .map((option) => option.value)
    .filter(Boolean);
  try {
    await api("/api/v1/datasets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: state.projectId, name, asset_ids: assetIds }),
    });
    event.currentTarget.reset();
    setFeedback("dataset-create-status", "数据集草稿已创建", "success");
    await loadDatasets(false);
  } catch (error) {
    setFeedback("dataset-create-status", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function importAnnotations(event) {
  event.preventDefault();
  const datasetId = byId("annotation-dataset").value;
  if (!datasetId) return;
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  setFeedback("annotation-import-status", "正在导入并检查文件格式");
  try {
    const [sequences, actions, errors] = await Promise.all([
      byId("sequences-file").files[0].text(),
      byId("actions-file").files[0].text(),
      byId("errors-file").files[0].text(),
    ]);
    await api(`/api/v1/datasets/${encodeURIComponent(datasetId)}/annotations`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ annotations: { sequences, actions, errors } }),
    });
    event.currentTarget.reset();
    setFeedback("annotation-import-status", "标注文件导入完成", "success");
    await loadDatasets(false);
  } catch (error) {
    setFeedback("annotation-import-status", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function handleDatasetAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const action = button.dataset.action;
  const id = button.dataset.id;
  const suffix = action === "validate-dataset" ? "validate" : "freeze";
  button.disabled = true;
  try {
    await api(`/api/v1/datasets/${encodeURIComponent(id)}/${suffix}`, { method: "POST" });
    showNotice(action === "validate-dataset" ? "数据集校验已提交" : "数据集已冻结", action === "validate-dataset" ? "校验结果会在版本列表中更新。" : "该版本现在可用于训练，内容不可再修改。", "success");
    await loadDatasets(false);
  } catch (error) {
    showNotice("数据集操作失败", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function submitTraining(event) {
  event.preventDefault();
  const datasetVersionId = byId("training-dataset").value;
  if (!datasetVersionId) return;
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  setFeedback("training-submit-status", "正在提交任务");
  const payload = {
    project_id: state.projectId,
    dataset_version_id: datasetVersionId,
    seed: Number(byId("training-seed").value),
    config: {
      epochs: Number(byId("training-epochs").value),
      batch_size: Number(byId("training-batch-size").value),
      learning_rate: Number(byId("training-learning-rate").value),
    },
  };
  try {
    const created = await api("/api/v1/training-runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    setFeedback("training-submit-status", "任务已进入队列", "success");
    await loadRuns(false);
    const id = itemId(created, "training_run_id", "run_id", "id");
    if (id) await selectRun(id);
  } catch (error) {
    setFeedback("training-submit-status", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function cancelSelectedRun() {
  if (!state.selectedRunId) return;
  byId("cancel-run").disabled = true;
  try {
    await api(`/api/v1/training-runs/${encodeURIComponent(state.selectedRunId)}/cancel`, { method: "POST" });
    showNotice("取消请求已提交", "Worker 将在安全检查点停止任务。", "success");
    await loadRuns(false);
  } catch (error) {
    showNotice("无法取消任务", error.message, "error");
  } finally {
    byId("cancel-run").disabled = false;
  }
}

async function handleRunTableAction(event) {
  const button = event.target.closest("button[data-action='select-run']");
  if (button) await selectRun(button.dataset.id);
}

async function handleModelAction(event) {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const id = button.dataset.id;
  if (button.dataset.action === "deploy-model") {
    switchView("deployments");
    byId("deploy-model").value = id;
    byId("deploy-model").focus();
    return;
  }
  button.disabled = true;
  try {
    await api(`/api/v1/models/${encodeURIComponent(id)}/validate`, { method: "POST" });
    showNotice("模型验证已提交", "检查点、标签映射、输入尺寸和预热推理结果将写入模型记录。", "success");
    await loadModels(false);
  } catch (error) {
    showNotice("模型验证失败", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function deployModel(event) {
  event.preventDefault();
  const modelVersionId = byId("deploy-model").value;
  if (!modelVersionId) {
    showNotice("请选择模型", "只有通过验证门禁的模型可以部署。", "warning");
    return;
  }
  const button = event.currentTarget.querySelector('button[type="submit"]');
  button.disabled = true;
  try {
    await api("/api/v1/deployments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ project_id: state.projectId, model_version_id: modelVersionId, target: "local" }),
    });
    showNotice("部署已提交", "系统将在预热和兼容性检查通过后原子切换生产模型。", "success");
    await loadDeployments(false);
  } catch (error) {
    showNotice("部署失败", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

async function handleDeploymentAction(event) {
  const button = event.target.closest("button[data-action='rollback-deployment']");
  if (!button) return;
  button.disabled = true;
  try {
    await api(`/api/v1/deployments/${encodeURIComponent(button.dataset.id)}/rollback`, { method: "POST" });
    showNotice("回滚已提交", "上一健康模型验证通过后将重新激活。", "success");
    await loadDeployments(false);
  } catch (error) {
    showNotice("回滚失败", error.message, "error");
  } finally {
    button.disabled = false;
  }
}

function renderProcedure(snapshotSop = null) {
  const configuredSteps = state.sop?.steps || [];
  const runtimeSteps = snapshotSop?.steps;
  const runtimeById = new Map((runtimeSteps || []).map((step) => [step.step_id, step]));
  const steps = configuredSteps.map((step) => ({
    ...step,
    state: runtimeById.get(step.step_id)?.state || "pending",
  }));
  const list = byId("step-list");
  list.replaceChildren();
  if (!steps.length) {
    const empty = document.createElement("li");
    empty.className = "step-empty";
    empty.textContent = "未配置 SOP 步骤";
    list.append(empty);
    return;
  }
  steps.forEach((step, index) => {
    const item = document.createElement("li");
    item.className = "step";
    item.dataset.state = step.state;
    item.dataset.index = String(index + 1).padStart(2, "0");
    const name = document.createElement("strong");
    name.textContent = formatAction(step.action);
    const detail = document.createElement("span");
    const relation = [step.object, step.target, step.tool].filter(Boolean).join(" · ");
    detail.textContent = relation || step.step_id;
    item.append(name, detail);
    list.append(item);
  });
  const completed = snapshotSop?.completed || 0;
  byId("progress-count").textContent = `${completed} / ${steps.length}`;
  byId("progress-bar").style.width = `${steps.length ? (completed / steps.length) * 100 : 0}%`;
}

function renderSnapshot() {
  const session = state.session;
  const running = session && ["starting", "running", "stopping"].includes(session.status);
  byId("start-button").disabled = Boolean(running);
  byId("stop-button").disabled = !running;
  if (!session) {
    byId("session-name").textContent = "尚未启动";
    byId("source-display").textContent = "无视频源";
    byId("session-status").textContent = "待机";
    byId("session-status").dataset.status = "created";
    renderProcedure();
    return;
  }
  byId("session-name").textContent = session.name;
  byId("source-display").textContent = session.source?.display || "视频源";
  byId("session-status").textContent = STATUS_NAMES[session.status] || session.status;
  byId("session-status").dataset.status = session.status;
  byId("metric-frames").textContent = String(session.frame_count || 0);
  byId("metric-fps").textContent = Number.isFinite(session.source_fps)
    ? `源帧率 ${session.source_fps.toFixed(1)} FPS`
    : "源帧率 --";
  if (session.stream_ready && byId("video-stream").hidden) {
    const stream = byId("video-stream");
    stream.src = `/api/v1/sessions/${session.session_id}/stream.mjpg`;
    stream.hidden = false;
    byId("video-placeholder").classList.add("hidden");
  }
  renderProcedure(session.sop);
  if (session.latest_prediction) renderPrediction(session.latest_prediction);
  if (session.last_error) showNotice("会话失败", session.last_error, "error");
}

function renderPrediction(prediction) {
  const action = formatAction(prediction.action);
  const visualError = formatError(prediction.visual_error);
  const latency = Number(prediction.latency_ms);
  byId("metric-action").textContent = action;
  byId("metric-action-confidence").textContent = `置信度 ${percent(prediction.action_confidence)}`;
  byId("metric-error").textContent = visualError;
  byId("metric-error-confidence").textContent = prediction.visual_error === "none"
    ? "状态正常"
    : `置信度 ${percent(prediction.error_confidence)}`;
  byId("metric-latency").textContent = Number.isFinite(latency) ? `${latency.toFixed(1)} ms` : "-- ms";
  byId("overlay-action").textContent = action;
  byId("overlay-confidence").textContent = `置信度 ${percent(prediction.action_confidence)}`;
  byId("video-overlay").hidden = false;
}

function reduceEvent(event) {
  if (!event || !Number.isInteger(event.seq) || state.eventSeqs.has(event.seq)) return;
  state.eventSeqs.add(event.seq);
  state.events.push(event);
  state.events.sort((a, b) => a.seq - b.seq);
  if (event.kind === "prediction") renderPrediction(event.payload);
  if (event.kind === "conformance") {
    byId("metric-error").textContent = formatError(event.payload.error_type);
    byId("metric-error-confidence").textContent = event.payload.reason || "工序规则异常";
    showNotice("检测到工序异常", formatError(event.payload.error_type), "error");
  }
  renderEvents();
}

function renderEvents() {
  const table = byId("event-table");
  table.replaceChildren();
  const visible = state.events.slice(-100).reverse();
  byId("event-count").textContent = `${state.events.length} 条事件`;
  if (!visible.length) {
    const row = document.createElement("tr");
    row.className = "empty-row";
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.textContent = "启动监控后，检测事件将在此显示";
    row.append(cell);
    table.append(row);
    return;
  }
  visible.forEach((event) => {
    const row = document.createElement("tr");
    const seq = document.createElement("td");
    seq.textContent = `#${event.seq}`;
    const time = document.createElement("td");
    time.textContent = new Date(event.emitted_at).toLocaleTimeString("zh-CN", { hour12: false });
    const kindCell = document.createElement("td");
    const kind = document.createElement("span");
    kind.className = "event-kind";
    kind.dataset.kind = event.kind;
    kind.textContent = event.kind === "prediction" ? "动作" : event.kind === "conformance" ? "工序异常" : "会话状态";
    kindCell.append(kind);
    const value = document.createElement("td");
    const frame = document.createElement("td");
    frame.textContent = event.frame == null ? "--" : String(event.frame);
    const detail = document.createElement("td");
    if (event.kind === "prediction") {
      value.textContent = formatAction(event.payload.action);
      const latency = Number(event.payload.latency_ms);
      detail.textContent = `${percent(event.payload.action_confidence)} · ${Number.isFinite(latency) ? `${latency.toFixed(1)} ms` : "--"}`;
    } else if (event.kind === "conformance") {
      value.textContent = formatError(event.payload.error_type);
      detail.textContent = event.payload.reason || "--";
    } else {
      value.textContent = STATUS_NAMES[event.payload.status] || event.payload.status;
      detail.textContent = event.payload.reason || "--";
    }
    row.append(seq, time, kindCell, value, frame, detail);
    table.append(row);
  });
}

function resetEventView() {
  state.events = [];
  state.eventSeqs = new Set();
  renderEvents();
}

async function buildSource() {
  if (state.sourceMode === "demo") return { kind: "demo" };
  if (state.sourceMode === "rtsp") {
    const url = byId("rtsp-url").value.trim();
    if (!url) throw new Error("请输入 RTSP 地址");
    return { kind: "rtsp", url };
  }
  const file = byId("video-file").files[0];
  if (!file) throw new Error("请选择视频文件");
  const body = new FormData();
  body.append("file", file);
  const upload = await api(projectPath("/api/v1/uploads"), { method: "POST", body });
  return { kind: "upload", upload_id: upload.upload_id };
}

async function startMonitoring() {
  hideNotice();
  byId("start-button").disabled = true;
  try {
    if (state.session) {
      closeSocket();
      await api(`/api/v1/sessions/${state.session.session_id}`, { method: "DELETE" });
    }
    resetEventView();
    const source = await buildSource();
    const payload = {
      name: `工位监控 · ${new Date().toLocaleTimeString("zh-CN", { hour12: false })}`,
      source,
    };
    if (state.projectId) payload.project_id = state.projectId;
    const created = await api("/api/v1/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    state.session = created;
    renderSnapshot();
    await loadEventHistory();
    connectSocket();
    state.session = await api(`/api/v1/sessions/${created.session_id}/start`, { method: "POST" });
    const stream = byId("video-stream");
    stream.src = `/api/v1/sessions/${created.session_id}/stream.mjpg`;
    stream.hidden = false;
    byId("video-placeholder").classList.add("hidden");
    renderSnapshot();
    beginPolling();
  } catch (error) {
    showNotice("无法启动监控", error.message, "error");
    byId("start-button").disabled = false;
  }
}

async function stopMonitoring() {
  if (!state.session) return;
  byId("stop-button").disabled = true;
  try {
    state.session = await api(`/api/v1/sessions/${state.session.session_id}/stop?finalize=true`, { method: "POST" });
    await loadEventHistory();
    renderSnapshot();
    closeSocket();
  } catch (error) {
    showNotice("停止失败", error.message, "error");
  }
}

async function loadEventHistory() {
  if (!state.session) return;
  const after = state.events.length ? state.events[state.events.length - 1].seq : 0;
  const result = await api(`/api/v1/sessions/${state.session.session_id}/events?after=${after}`);
  result.items.forEach(reduceEvent);
}

function connectSocket() {
  closeSocket();
  if (!state.session) return;
  const cursor = state.events.length ? state.events[state.events.length - 1].seq : 0;
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${protocol}//${window.location.host}/api/v1/sessions/${state.session.session_id}/events/ws?after=${cursor}`;
  const socket = new WebSocket(url);
  socket.intentionalClose = false;
  state.socket = socket;
  socket.onmessage = (message) => {
    const value = JSON.parse(message.data);
    if (value.error) {
      showNotice("事件连接异常", value.error.message, "error");
      return;
    }
    reduceEvent(value);
  };
  socket.onclose = () => {
    if (
      !socket.intentionalClose
      && state.socket === socket
      && state.session
      && ["starting", "running"].includes(state.session.status)
    ) {
      clearTimeout(state.reconnectTimer);
      state.reconnectTimer = setTimeout(connectSocket, 1200);
    }
  };
}

function closeSocket() {
  clearTimeout(state.reconnectTimer);
  const socket = state.socket;
  state.socket = null;
  if (socket) {
    socket.intentionalClose = true;
    socket.close();
  }
}

function beginPolling() {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    if (!state.session) return;
    try {
      state.session = await api(`/api/v1/sessions/${state.session.session_id}`);
      renderSnapshot();
      if (["stopped", "ended", "failed"].includes(state.session.status)) {
        await loadEventHistory();
        clearInterval(state.pollTimer);
      }
    } catch (error) {
      showNotice("状态更新失败", error.message, "error");
    }
  }, 750);
}

async function resumeExistingSession() {
  const result = await api(projectPath("/api/v1/sessions"));
  if (!result.items.length) return;
  const sessions = result.items.slice().sort((a, b) => a.created_at.localeCompare(b.created_at));
  state.session = sessions[sessions.length - 1];
  resetEventView();
  await loadEventHistory();
  renderSnapshot();
  if (state.session.stream_ready) {
    const stream = byId("video-stream");
    stream.src = `/api/v1/sessions/${state.session.session_id}/stream.mjpg`;
    stream.hidden = false;
    byId("video-placeholder").classList.add("hidden");
  }
  if (["starting", "running", "stopping"].includes(state.session.status)) {
    connectSocket();
    beginPolling();
  }
}

function bindInterface() {
  document.querySelectorAll("[data-view-target]").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.viewTarget));
  });
  document.querySelectorAll("[data-view-link]").forEach((button) => {
    button.addEventListener("click", () => switchView(button.dataset.viewLink));
  });
  document.querySelectorAll("[data-data-tab]").forEach((button) => {
    button.addEventListener("click", () => switchDataTab(button.dataset.dataTab));
  });
  document.querySelectorAll('input[name="source-mode"]').forEach((input) => {
    input.addEventListener("change", () => setSourceMode(input.value));
  });
  byId("menu-button").addEventListener("click", openSidebar);
  byId("sidebar-scrim").addEventListener("click", closeSidebar);
  byId("global-refresh").addEventListener("click", refreshCurrentView);
  byId("notice-close").addEventListener("click", hideNotice);
  byId("project-select").addEventListener("change", async (event) => {
    state.projectId = event.target.value;
    state.selectedRunId = "";
    state.selectedRun = null;
    try {
      window.localStorage.setItem("sop-project-id", state.projectId);
    } catch (_) {
      // The selection still works for the current page.
    }
    const sopResult = await optionalApi(projectPath("/api/v1/sop"));
    if (sopResult.ok) {
      state.sop = sopResult.data;
      renderProcedure();
    }
    await refreshCurrentView();
  });
  byId("asset-upload-form").addEventListener("submit", uploadAsset);
  byId("dataset-create-form").addEventListener("submit", createDataset);
  byId("annotation-import-form").addEventListener("submit", importAnnotations);
  byId("dataset-table").addEventListener("click", handleDatasetAction);
  byId("training-form").addEventListener("submit", submitTraining);
  byId("run-table").addEventListener("click", handleRunTableAction);
  byId("cancel-run").addEventListener("click", cancelSelectedRun);
  byId("model-table").addEventListener("click", handleModelAction);
  byId("deploy-form").addEventListener("submit", deployModel);
  byId("deployment-table").addEventListener("click", handleDeploymentAction);
  byId("refresh-assets").addEventListener("click", () => loadAssets());
  byId("refresh-datasets").addEventListener("click", () => loadDatasets());
  byId("refresh-runs").addEventListener("click", () => loadRuns());
  byId("refresh-models").addEventListener("click", () => loadModels());
  byId("refresh-deployments").addEventListener("click", () => loadDeployments());
  byId("start-button").addEventListener("click", startMonitoring);
  byId("stop-button").addEventListener("click", stopMonitoring);
  byId("clear-view-button").addEventListener("click", resetEventView);
  byId("video-stream").addEventListener("error", () => {
    if (state.session?.status === "running") showNotice("视频等待中", "检测已启动，正在等待首个预览帧。");
  });
  window.addEventListener("hashchange", () => switchView(window.location.hash.slice(1), false));
}

async function bootstrap() {
  bindInterface();
  const systemResult = await optionalApi("/api/v1/system");
  if (systemResult.ok) {
    state.system = systemResult.data;
    renderSystem();
  } else {
    setHealth("service-health", "服务不可用", "error");
    setHealth("model-health", "模型未知", "error");
    showNotice("监控服务初始化失败", systemResult.error.message, "error");
  }
  await loadProjects();
  const sopResult = await optionalApi(projectPath("/api/v1/sop"));
  if (sopResult.ok) {
    state.sop = sopResult.data;
    renderProcedure();
  }
  try {
    await resumeExistingSession();
  } catch (error) {
    showNotice("历史会话读取失败", error.message, "error");
  }
  const initialView = window.location.hash.slice(1);
  switchView(Object.hasOwn(VIEW_META, initialView) ? initialView : "overview", false);
}

setInterval(() => {
  byId("clock").textContent = new Date().toLocaleTimeString("zh-CN", { hour12: false });
}, 1000);

window.addEventListener("beforeunload", () => {
  closeSocket();
  clearInterval(state.pollTimer);
  clearInterval(state.platformPollTimer);
});

bootstrap();
