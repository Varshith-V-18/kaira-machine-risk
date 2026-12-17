// Frontend for the Machine Data & Risk Prediction app.
// Everything about machines is driven by the field configuration loaded from
// the backend: forms and table columns are generated, never hardcoded.

const state = {
  fields: [],
  machines: [],
  modelInfo: null,        // features the ML model was trained on (null if ML service is down)
  editingMachineId: null,
  editingFieldId: null,
};

// ---------- helpers ----------

const $ = (sel) => document.querySelector(sel);

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

async function api(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data.detail;
    const err = new Error(
      typeof detail === "string" ? detail : detail?.message || `Request failed (${res.status})`
    );
    err.errors = detail?.errors || [];
    throw err;
  }
  return data;
}

let toastTimer;
function toast(message, isError = false) {
  const el = $("#toast");
  el.textContent = message;
  el.className = `toast${isError ? " error" : ""}`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3500);
}

function riskBadge(prediction) {
  if (!prediction) return '<span class="badge none">Not run</span>';
  return `<span class="badge ${esc(prediction.risk_level)}">${esc(prediction.risk_level)}</span>`;
}

function machineName(m) {
  return m.data.machine_name || `Machine #${m.id}`;
}

const modelFeatures = () => new Set((state.modelInfo?.features || []).map((f) => f.name));

// ---------- tabs ----------

document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".panel").forEach((p) => p.classList.add("hidden"));
    $(`#tab-${btn.dataset.tab}`).classList.remove("hidden");
  });
});

// ---------- loading ----------

async function loadAll() {
  [state.fields, state.machines] = await Promise.all([api("GET", "/api/fields"), api("GET", "/api/machines")]);
  try {
    state.modelInfo = await api("GET", "/api/model-info");
  } catch {
    state.modelInfo = null;
  }
  renderAll();
}

function renderAll() {
  renderStats();
  renderRiskChart();
  renderFieldTable();
  renderMachineForm();
  renderMachineTable();
  renderPredictSelect();
  renderModelInfo();
}

// ---------- summary ----------

function renderStats() {
  $("#stat-machines").textContent = state.machines.length;
  $("#stat-high").textContent = state.machines.filter((m) => m.latest_prediction?.risk_level === "High").length;
  $("#stat-fields").textContent = state.fields.length;
  $("#stat-predicted").textContent = state.machines.filter((m) => m.latest_prediction).length;

  const pill = $("#ml-status");
  pill.classList.toggle("online", !!state.modelInfo);
  pill.classList.toggle("offline", !state.modelInfo);
  pill.querySelector(".status-text").textContent = state.modelInfo
    ? `ML model v${state.modelInfo.version} online`
    : "ML service offline";
}

// ---------- risk overview donut ----------

const RISK_SEGMENTS = [
  { key: "High", label: "High risk", color: "var(--chart-high)" },
  { key: "Medium", label: "Medium risk", color: "var(--chart-medium)" },
  { key: "Low", label: "Low risk", color: "var(--chart-low)" },
  { key: null, label: "Not assessed", color: "var(--chart-none)" },
];

function renderRiskChart() {
  const total = state.machines.length;
  const counts = RISK_SEGMENTS.map((seg) =>
    state.machines.filter((m) => (m.latest_prediction?.risk_level ?? null) === seg.key).length
  );
  const svg = $("#risk-donut");
  const r = 50;
  const circumference = 2 * Math.PI * r;
  const nonZero = counts.filter((c) => c > 0).length;
  const gap = nonZero > 1 ? 2 : 0; // 2px surface gap between segments

  let offset = 0;
  let segs = "";
  RISK_SEGMENTS.forEach((seg, i) => {
    if (!counts[i]) return;
    const len = (counts[i] / total) * circumference;
    segs += `<circle class="seg" data-i="${i}" cx="60" cy="60" r="${r}"
      stroke="${seg.color}" stroke-dasharray="${Math.max(len - gap, 0.5)} ${circumference}"
      stroke-dashoffset="${-offset}"></circle>`;
    offset += len;
  });
  svg.innerHTML = `<circle class="track" cx="60" cy="60" r="${r}"></circle>${segs}`;
  $("#donut-total").textContent = total;

  $("#risk-legend").innerHTML = total
    ? RISK_SEGMENTS.map((seg, i) => `
        <li data-i="${i}">
          <span class="swatch" style="background:${seg.color}"></span>
          <span>${seg.label}</span>
          <span class="count">${counts[i]}</span>
          <span class="pct">${Math.round((counts[i] / total) * 100)}%</span>
        </li>`).join("")
    : '<li class="donut-empty">Add machines and run predictions to see the risk split.</li>';

  // Hover: segment <-> legend row highlight + tooltip
  const tip = $("#donut-tip");
  const highlight = (i, evt) => {
    document.querySelectorAll("#risk-donut .seg, #risk-legend li").forEach((el) =>
      el.classList.toggle("active", el.dataset.i === String(i))
    );
    if (i === null || !counts[i]) return tip.classList.add("hidden");
    const pct = Math.round((counts[i] / total) * 100);
    tip.textContent = `${RISK_SEGMENTS[i].label}: ${counts[i]} machine${counts[i] === 1 ? "" : "s"} (${pct}%)`;
    const box = $(".donut-box").getBoundingClientRect();
    const x = evt && evt.clientX ? evt.clientX - box.left : box.width / 2;
    const y = evt && evt.clientY ? evt.clientY - box.top : 10;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
    tip.classList.remove("hidden");
  };
  document.querySelectorAll("#risk-donut .seg, #risk-legend li[data-i]").forEach((el) => {
    el.addEventListener("mousemove", (e) => highlight(Number(el.dataset.i), e));
    el.addEventListener("mouseleave", () => highlight(null));
  });
}

// ---------- field configuration ----------

function renderFieldTable() {
  const used = modelFeatures();
  $("#field-table tbody").innerHTML = state.fields.map((f) => `
    <tr>
      <td class="name">${esc(f.label)}</td>
      <td><code>${esc(f.key)}</code></td>
      <td><span class="tag ${esc(f.type)}">${esc(f.type)}</span></td>
      <td>${f.required ? "Required" : '<span class="muted">Optional</span>'}</td>
      <td>${esc(f.options.join(", ")) || '<span class="muted">-</span>'}</td>
      <td>${state.modelInfo ? (used.has(f.key) ? '<span class="yes">✓ Yes</span>' : '<span class="muted">No</span>') : '<span class="muted">?</span>'}</td>
      <td class="row-actions">
        <button class="small" data-edit-field="${f.id}">Edit</button>
        <button class="small danger" data-delete-field="${f.id}">Delete</button>
      </td>
    </tr>`).join("");
}

$("#field-type").addEventListener("change", (e) => {
  $("#field-options-wrap").classList.toggle("hidden", e.target.value !== "dropdown");
});

function resetFieldForm() {
  state.editingFieldId = null;
  $("#field-form").reset();
  $("#field-type").disabled = false;
  $("#field-options-wrap").classList.add("hidden");
  $("#field-form-title").textContent = "Add field";
  $("#field-submit").textContent = "Add field";
  $("#field-cancel").classList.add("hidden");
}

$("#field-cancel").addEventListener("click", resetFieldForm);

$("#field-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const label = $("#field-label").value.trim();
  if (!label) return toast("Field name is required", true);
  const type = $("#field-type").value;
  const options = $("#field-options").value.split(",").map((s) => s.trim()).filter(Boolean);
  const body = { label, required: $("#field-required").checked };
  if (type === "dropdown") body.options = options;

  try {
    if (state.editingFieldId) {
      await api("PUT", `/api/fields/${state.editingFieldId}`, body);
      toast(`Field "${label}" updated`);
    } else {
      await api("POST", "/api/fields", { ...body, type, options });
      toast(`Field "${label}" added`);
    }
    resetFieldForm();
    await loadAll();
  } catch (err) {
    toast(err.message, true);
  }
});

$("#field-table").addEventListener("click", async (e) => {
  const editId = e.target.dataset.editField;
  const deleteId = e.target.dataset.deleteField;

  if (editId) {
    const f = state.fields.find((x) => x.id === Number(editId));
    state.editingFieldId = f.id;
    $("#field-label").value = f.label;
    $("#field-type").value = f.type;
    $("#field-type").disabled = true; // type is fixed so existing data stays valid
    $("#field-required").checked = f.required;
    $("#field-options").value = f.options.join(", ");
    $("#field-options-wrap").classList.toggle("hidden", f.type !== "dropdown");
    $("#field-form-title").textContent = `Edit field: ${f.label}`;
    $("#field-submit").textContent = "Save changes";
    $("#field-cancel").classList.remove("hidden");
    $("#field-label").focus();
  }

  if (deleteId) {
    const f = state.fields.find((x) => x.id === Number(deleteId));
    if (!confirm(`Delete field "${f.label}"? Its values will be removed from all machines.`)) return;
    try {
      await api("DELETE", `/api/fields/${f.id}`);
      toast(`Field "${f.label}" deleted`);
      await loadAll();
    } catch (err) {
      toast(err.message, true);
    }
  }
});

// ---------- machine records ----------

function inputFor(f, value) {
  const id = `mf-${esc(f.key)}`;
  const req = f.required ? "required" : "";
  const v = value ?? "";
  if (f.type === "dropdown") {
    const opts = f.options.map((o) => `<option ${o === v ? "selected" : ""}>${esc(o)}</option>`).join("");
    return `<select id="${id}" name="${esc(f.key)}" ${req}><option value="">Select…</option>${opts}</select>`;
  }
  const type = f.type === "number" ? 'type="number" step="any"' : 'type="text"';
  return `<input id="${id}" name="${esc(f.key)}" ${type} value="${esc(v)}" ${req}>`;
}

function renderMachineForm(values = {}) {
  $("#machine-form-fields").innerHTML = state.fields.map((f) => `
    <label for="mf-${esc(f.key)}">
      <span>${esc(f.label)} ${f.required ? '<span class="req">*</span>' : ""}</span>
      ${inputFor(f, values[f.key])}
    </label>`).join("");
}

function resetMachineForm() {
  state.editingMachineId = null;
  renderMachineForm();
  $("#machine-errors").innerHTML = "";
  $("#machine-form-title").textContent = "Add machine";
  $("#machine-submit").textContent = "Add machine";
  $("#machine-cancel").classList.add("hidden");
}

$("#machine-cancel").addEventListener("click", resetMachineForm);

$("#machine-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const data = {};
  for (const f of state.fields) {
    const el = document.getElementById(`mf-${f.key}`);
    if (el && el.value !== "") data[f.key] = el.value;
  }
  $("#machine-errors").innerHTML = "";
  try {
    if (state.editingMachineId) {
      await api("PUT", `/api/machines/${state.editingMachineId}`, { data });
      toast("Machine updated");
    } else {
      await api("POST", "/api/machines", { data });
      toast("Machine added");
    }
    resetMachineForm();
    await loadAll();
  } catch (err) {
    const errors = err.errors.length ? err.errors : [err.message];
    $("#machine-errors").innerHTML = errors.map((x) => `<li>${esc(x)}</li>`).join("");
  }
});

function renderMachineTable() {
  $("#machine-table thead").innerHTML =
    `<tr><th>ID</th>${state.fields.map((f) => `<th>${esc(f.label)}</th>`).join("")}<th>Risk</th><th></th></tr>`;
  $("#machine-table tbody").innerHTML = state.machines.map((m) => `
    <tr>
      <td class="id">#${m.id}</td>
      ${state.fields.map((f, i) => `<td${i === 0 ? ' class="name"' : ""}>${
        m.data[f.key] === undefined ? '<span class="muted">-</span>' : esc(m.data[f.key])
      }</td>`).join("")}
      <td>${riskBadge(m.latest_prediction)}</td>
      <td class="row-actions">
        <button class="small ghost-primary" data-predict="${m.id}">Predict</button>
        <button class="small" data-edit="${m.id}">Edit</button>
        <button class="small danger" data-delete="${m.id}">Delete</button>
      </td>
    </tr>`).join("");
  $("#machine-empty").classList.toggle("hidden", state.machines.length > 0);
}

$("#machine-table").addEventListener("click", async (e) => {
  const { edit, delete: del, predict } = e.target.dataset;

  if (edit) {
    const m = state.machines.find((x) => x.id === Number(edit));
    state.editingMachineId = m.id;
    renderMachineForm(m.data);
    $("#machine-errors").innerHTML = "";
    $("#machine-form-title").textContent = `Edit machine: ${machineName(m)}`;
    $("#machine-submit").textContent = "Save changes";
    $("#machine-cancel").classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  if (del) {
    const m = state.machines.find((x) => x.id === Number(del));
    if (!confirm(`Delete "${machineName(m)}"?`)) return;
    try {
      await api("DELETE", `/api/machines/${m.id}`);
      if (state.editingMachineId === m.id) resetMachineForm();
      toast("Machine deleted");
      await loadAll();
    } catch (err) {
      toast(err.message, true);
    }
  }

  if (predict) {
    document.querySelector('.tab[data-tab="predict"]').click();
    $("#predict-machine").value = predict;
    runPrediction();
  }
});

// ---------- risk prediction ----------

function renderPredictSelect() {
  const current = $("#predict-machine").value;
  $("#predict-machine").innerHTML = state.machines.length
    ? state.machines.map((m) => `<option value="${m.id}">#${m.id} - ${esc(machineName(m))}</option>`).join("")
    : '<option value="">No machines available</option>';
  if (current && state.machines.some((m) => String(m.id) === current)) $("#predict-machine").value = current;
}

const COLORS = { Low: "var(--chart-low)", Medium: "var(--chart-medium)", High: "var(--chart-high)" };

function renderPrediction(machine, p) {
  const bars = Object.entries(p.probabilities).map(([label, prob]) => `
    <div class="bar-row">
      <span>${esc(label)}</span>
      <div class="bar"><span style="width:${prob * 100}%;background:${COLORS[label] || "var(--primary)"}"></span></div>
      <span>${Math.round(prob * 100)}%</span>
    </div>`).join("");

  const ignored = p.ignored_features.length
    ? `<div class="note">Stored but <b>not used</b> by model v${esc(p.model_version)}: ${p.ignored_features.map(esc).join(", ")}.
       The model was trained only on ${p.used_features.map(esc).join(", ")}. See README → "Dynamic field challenge".</div>`
    : "";

  $("#predict-result").innerHTML = `
    <div class="result ${esc(p.risk_level)}">
      <div class="machine">${esc(machineName(machine))}</div>
      <div class="level ${esc(p.risk_level)}">Risk Level: ${esc(p.risk_level)}</div>
      ${bars}
      <p class="meta">Model v${esc(p.model_version)} · features used: ${p.used_features.map(esc).join(", ")}</p>
      ${ignored}
    </div>`;
  $("#predict-result").classList.remove("hidden");
}

async function runPrediction() {
  const id = $("#predict-machine").value;
  if (!id) return toast("Add a machine first", true);
  const btn = $("#predict-run");
  btn.disabled = true;
  btn.textContent = "Predicting…";
  try {
    const result = await api("POST", `/api/machines/${id}/predict`);
    await loadAll();
    renderPrediction(state.machines.find((m) => m.id === Number(id)), result);
  } catch (err) {
    const msg = err.errors.length ? `${err.message}: ${err.errors.join("; ")}` : err.message;
    $("#predict-result").innerHTML = `<div class="result error"><ul class="errors"><li>${esc(msg)}</li></ul></div>`;
    $("#predict-result").classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run prediction";
  }
}

$("#predict-run").addEventListener("click", runPrediction);
$("#predict-machine").addEventListener("change", () => $("#predict-result").classList.add("hidden"));

function renderModelInfo() {
  const info = state.modelInfo;
  if (!info) {
    $("#model-info").innerHTML = '<ul class="errors"><li>ML service is not reachable. Start it on port 8001.</li></ul>';
    return;
  }
  const used = modelFeatures();
  const unused = state.fields.filter((f) => f.type !== "text" && !used.has(f.key)).map((f) => f.label);
  $("#model-info").innerHTML = `
    <div class="info-row"><span>Algorithm</span><b>${esc(info.algorithm)}</b></div>
    <div class="info-row"><span>Version</span><b>${esc(info.version)}</b></div>
    <div class="info-row"><span>Trained</span><b>${esc(info.trained_at.replace("T", " ").slice(0, 16))}</b></div>
    <div class="info-row"><span>Test accuracy</span><b>${Math.round(info.test_accuracy * 100)}% <span class="muted">(synthetic)</span></b></div>
    <div class="info-block">Input features<br>${info.features.map((f) => `<span class="tag number">${esc(f.name)}</span>`).join("")}</div>
    ${unused.length ? `<div class="note">Not used by this model: ${unused.map(esc).join(", ")}. Retraining would be needed to use them.</div>` : ""}`;
}

loadAll().catch((err) => toast(`Could not load data: ${err.message}`, true));
