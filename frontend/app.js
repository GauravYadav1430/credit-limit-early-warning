const state = {
  overview: null,
  month: "2006-03",
  budget: 10,
  model: "logistic_regression",
  charts: {},
};

const fmtINR = (val) =>
  val === null || val === undefined || Number.isNaN(val)
    ? "—"
    : "₹" + Number(val).toLocaleString("en-IN", { maximumFractionDigits: 0 });

const fmtINR2 = (val) =>
  val === null || val === undefined || Number.isNaN(val)
    ? "—"
    : "₹" + Number(val).toLocaleString("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const fmtPct = (val) =>
  val === null || val === undefined || Number.isNaN(val)
    ? "N/A"
    : (Number(val) * 100).toFixed(1) + "%";

function outcomePill(status) {
  if (status === "Confirmed Breach") return `<span class="outcome-pill outcome-breach">● Confirmed Breach</span>`;
  if (status === "Known Non-Breach") return `<span class="outcome-pill outcome-nonbreach">● Non-Breach</span>`;
  if (status === "Prospective Forecast") return `<span class="outcome-pill outcome-forecast">◆ Prospective (2007-01)</span>`;
  return `<span class="outcome-pill outcome-unknown">○ Unknown (No t+1)</span>`;
}

async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "API request failed");
  }
  return res.json();
}

async function init() {
  setupNavigation();
  setupControls();
  setupSimulator();

  try {
    const health = await apiGet("/api/health");
    document.getElementById("api-status-dot").className = "h-2 w-2 rounded-full bg-emerald-400";
    document.getElementById("api-status-text").textContent = `API Live (${health.models_loaded.length} ML Models)`;

    state.overview = await apiGet("/api/overview");
    populateSelectors();
    renderOverviewCharts();
    renderArenaTab();
    await loadAlerts();
    await loadCustomerAudit("A23", "2006-03");
    await runSimulator();
  } catch (err) {
    document.getElementById("api-status-dot").className = "h-2 w-2 rounded-full bg-rose-500";
    document.getElementById("api-status-text").textContent = "API Offline";
    console.error(err);
  }
}

function setupNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ["console", "audit", "simulator", "arena"].forEach((t) => {
        document.getElementById(`tab-${t}`).classList.toggle("hidden", t !== target);
      });
    });
  });
}

function switchTab(tabName) {
  document.querySelector(`.nav-tab[data-tab="${tabName}"]`)?.click();
}

function setupControls() {
  document.getElementById("month-select").addEventListener("change", (e) => {
    state.month = e.target.value;
    loadAlerts();
  });

  document.getElementById("model-select").addEventListener("change", (e) => {
    state.model = e.target.value;
    loadAlerts();
  });

  document.querySelectorAll(".budget-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.budget = Number(pill.dataset.budget);
      document.querySelectorAll(".budget-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      loadAlerts();
    });
  });

  document.getElementById("audit-load-btn").addEventListener("click", () => {
    const cid = document.getElementById("audit-cust-select").value;
    const m = document.getElementById("audit-month-select").value;
    loadCustomerAudit(cid, m);
  });
}

function populateSelectors() {
  const mSel = document.getElementById("month-select");
  mSel.innerHTML = state.overview.available_months
    .map((m) => `<option value="${m}" ${m === state.month ? "selected" : ""}>${m}${m === "2006-12" ? " (Final Forecast)" : ""}</option>`)
    .join("");

  const cSel = document.getElementById("audit-cust-select");
  cSel.innerHTML = state.overview.customer_ids
    .map((id) => `<option value="${id}" ${id === "A23" ? "selected" : ""}>${id}</option>`)
    .join("");

  const amSel = document.getElementById("audit-month-select");
  amSel.innerHTML = state.overview.monthly_trends
    .map((r) => `<option value="${r.month}" ${r.month === "2006-03" ? "selected" : ""}>${r.month}</option>`)
    .join("");
}

async function loadAlerts() {
  const data = await apiGet(`/api/alerts?month=${state.month}&budget=${state.budget}&model=${state.model}`);

  const banner = document.getElementById("month-status-banner");
  const bTitle = document.getElementById("month-status-title");
  const bSub = document.getElementById("month-status-sub");

  if (data.is_prospective_forecast) {
    banner.className = "rounded-xl border border-violet-500/40 bg-violet-500/15 px-3.5 py-2.5 text-xs";
    bTitle.className = "font-bold text-violet-300";
    bTitle.textContent = "FINAL PROSPECTIVE FORECAST";
    bSub.textContent = `Predicting ${data.target_month} (Workbook ends Dec 2006)`;
  } else {
    banner.className = "rounded-xl border border-sky-500/30 bg-sky-500/10 px-3.5 py-2.5 text-xs";
    bTitle.className = "font-bold text-sky-300";
    bTitle.textContent = "HISTORICAL TEST MONTH";
    bSub.textContent = `Predicting ${data.target_month} (Actuals verified where spent)`;
  }

  document.getElementById("kpi-alerts").textContent = `${data.ml_summary.alerts_issued} / ${data.eligible_customers}`;
  document.getElementById("kpi-ml-confirmed").textContent = data.ml_summary.confirmed_breaches;
  document.getElementById("kpi-ml-prec").textContent = `Known Precision: ${fmtPct(data.ml_summary.precision_known)} | Non-Breach: ${data.ml_summary.known_non_breaches}`;
  document.getElementById("kpi-base-confirmed").textContent = data.baseline_summary.confirmed_breaches;
  document.getElementById("kpi-base-prec").textContent = `Known Precision: ${fmtPct(data.baseline_summary.precision_known)} | Non-Breach: ${data.baseline_summary.known_non_breaches}`;
  document.getElementById("kpi-unknown").textContent = data.ml_summary.unknown_or_forecast;

  const modelLabels = {
    logistic_regression: "Logistic Regression",
    gradient_boosting: "Gradient Boosting",
    random_forest: "Random Forest",
  };
  document.getElementById("ml-table-title").textContent = `${modelLabels[state.model]} — Top ${data.ml_summary.alerts_issued} Alerts`;

  const renderRows = (rows, rankKey) =>
    rows
      .map(
        (r) => `
      <tr class="clickable-row" onclick="inspectCustomer('${r.customer_id}', '${r.month}')">
        <td class="font-mono-num px-3 py-2.5 font-bold text-slate-400">#${r.ranks[rankKey]}</td>
        <td class="px-3 py-2.5 font-bold text-sky-300">${r.customer_id}</td>
        <td class="font-mono-num px-3 py-2.5 text-right text-slate-200">${fmtINR(r.raw_spend)}</td>
        <td class="font-mono-num px-3 py-2.5 text-right text-slate-400">${fmtINR(r.limit)}</td>
        <td class="font-mono-num px-3 py-2.5 text-right font-semibold ${r.utilization > 1 ? "text-amber-300" : "text-slate-300"}">${fmtPct(r.utilization)}</td>
        <td class="font-mono-num px-3 py-2.5 text-right font-bold text-white">${fmtPct(r.scores[state.model])}</td>
        <td class="px-3 py-2.5">${outcomePill(r.outcome_status)}</td>
      </tr>`
      )
      .join("");

  document.getElementById("ml-alerts-tbody").innerHTML = renderRows(data.ml_alerts, state.model);
  document.getElementById("base-alerts-tbody").innerHTML = renderRows(data.baseline_alerts, "baseline");
}

window.inspectCustomer = async function (customerId, month) {
  document.getElementById("audit-cust-select").value = customerId;
  document.getElementById("audit-month-select").value = month;
  switchTab("audit");
  await loadCustomerAudit(customerId, month);
};

async function loadCustomerAudit(customerId, month) {
  const data = await apiGet(`/api/customer/${customerId}?month=${month}`);
  const p = data.profile;

  document.getElementById("audit-profile-strip").innerHTML = `
    <span class="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5">City: <strong class="text-white">${p.city}</strong></span>
    <span class="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5">Product: <strong class="text-white">${p.card_product}</strong></span>
    <span class="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5">Segment: <strong class="text-white">${p.segment}</strong></span>
    <span class="rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-1.5">Credit Limit: <strong class="font-mono-num text-sky-300">${fmtINR(p.limit)}</strong></span>
  `;

  const ms = data.month_summary;
  const sc = data.scored_record;
  const metrics = [
    ["Month-t Raw Spend", ms ? fmtINR(ms.raw_spend) : "No Activity", "text-white"],
    ["Current Utilization", ms && ms.utilization !== null ? fmtPct(ms.utilization) : "N/A", "text-amber-300"],
    ["Repayment Gap", ms ? fmtINR(ms.repayment_gap) : "N/A", "text-slate-200"],
    ["Prior Breach Rate", ms ? fmtPct(ms.prior_breach_rate) : "N/A", "text-sky-300"],
    ["ML Rank vs Base", sc ? `#${sc.ranks.logistic_regression} vs #${sc.ranks.baseline}` : "Train / Unscored", "text-indigo-300"],
    ["Observed t+1", ms ? ms.outcome_status : "No Activity", "text-emerald-400"],
  ];

  document.getElementById("audit-metrics-grid").innerHTML = metrics
    .map(
      ([lbl, val, cls]) => `
    <div class="glass-card rounded-xl p-3.5">
      <div class="text-[11px] text-slate-400">${lbl}</div>
      <div class="font-mono-num mt-1 text-sm font-bold ${cls}">${val}</div>
    </div>`
    )
    .join("");

  document.getElementById("audit-spend-title").textContent = `Raw Source Spend Transactions (${customerId} • ${data.selected_month})`;
  const spRows = data.current_month_transactions.spend || [];
  document.getElementById("audit-spend-tbody").innerHTML = spRows.length
    ? spRows
        .map(
          (t) => `
        <tr>
          <td class="font-mono-num px-4 py-2 text-slate-400">${t.sl_no}</td>
          <td class="font-mono-num px-4 py-2 text-slate-300">${t.date}</td>
          <td class="px-4 py-2 font-medium text-white">${t.category}</td>
          <td class="font-mono-num px-4 py-2 text-right font-semibold text-sky-300">${fmtINR2(t.amount)}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="4" class="px-4 py-5 text-center text-slate-500">No Spend transactions recorded in ${data.selected_month}.</td></tr>`;

  document.getElementById("audit-next-title").textContent = `Repayments (${data.selected_month}) & Next-Month Spend (${data.next_calendar_month || "t+1"})`;
  const rpRows = (data.current_month_transactions.repayment || []).map((t) => ({ ...t, kind: "Repay (t)" }));
  const nxRows = (data.next_month_spend_transactions || []).map((t) => ({ ...t, kind: "Spend (t+1)" }));
  const combined = [...rpRows, ...nxRows];
  document.getElementById("audit-repay-next-tbody").innerHTML = combined.length
    ? combined
        .map(
          (t) => `
        <tr class="${t.kind.includes("t+1") ? "bg-sky-500/5" : ""}">
          <td class="px-4 py-2 font-semibold ${t.kind.includes("t+1") ? "text-emerald-300" : "text-slate-300"}">${t.kind}</td>
          <td class="font-mono-num px-4 py-2 text-slate-400">${t.sl_no}</td>
          <td class="font-mono-num px-4 py-2 text-slate-300">${t.date}</td>
          <td class="px-4 py-2 text-white">${t.category}</td>
          <td class="font-mono-num px-4 py-2 text-right font-semibold text-white">${fmtINR2(t.amount)}</td>
        </tr>`
        )
        .join("")
    : `<tr><td colspan="5" class="px-4 py-5 text-center text-slate-500">No repayments in ${data.selected_month} and no spend in ${data.next_calendar_month}.</td></tr>`;

  document.getElementById("audit-history-tbody").innerHTML = data.full_history
    .map(
      (h) => `
    <tr class="clickable-row ${h.month === data.selected_month ? "bg-sky-500/15" : ""}" onclick="inspectCustomer('${customerId}', '${h.month}')">
      <td class="font-mono-num px-3 py-2 font-bold text-white">${h.month}</td>
      <td class="px-3 py-2 capitalize text-slate-400">${h.split}</td>
      <td class="font-mono-num px-3 py-2 text-right">${fmtINR(h.raw_spend)}</td>
      <td class="font-mono-num px-3 py-2 text-right">${fmtINR(h.repayment)}</td>
      <td class="font-mono-num px-3 py-2 text-right">${h.utilization !== null ? fmtPct(h.utilization) : "—"}</td>
      <td class="font-mono-num px-3 py-2 text-right">${fmtPct(h.prior_breach_rate)}</td>
      <td class="font-mono-num px-3 py-2 text-right">${fmtINR(h.next_month_raw_spend)}</td>
      <td class="px-3 py-2">${outcomePill(h.outcome_status)}</td>
    </tr>`
    )
    .join("");
}

function setupSimulator() {
  const priorSlider = document.getElementById("sim-prior");
  const priorVal = document.getElementById("sim-prior-val");
  priorSlider.addEventListener("input", () => {
    priorVal.textContent = (Number(priorSlider.value) * 100).toFixed(0) + "%";
  });

  const presets = {
    a23: { spend: 1418502.23, limit: 100001, repay: 420420.35, hasRepay: 1, prior: 0.89 },
    safe: { spend: 120000, limit: 500000, repay: 120000, hasRepay: 1, prior: 0.15 },
    micro: { spend: 285000, limit: 10000, repay: 0, hasRepay: 0, prior: 1.0 },
  };

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      document.getElementById("sim-spend").value = p.spend;
      document.getElementById("sim-limit").value = p.limit;
      document.getElementById("sim-repay").value = p.repay;
      document.getElementById("sim-has-repay").value = p.hasRepay;
      priorSlider.value = p.prior;
      priorVal.textContent = (p.prior * 100).toFixed(0) + "%";
      runSimulator();
    });
  });

  document.getElementById("sim-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSimulator();
  });
}

async function runSimulator() {
  const payload = {
    raw_spend: Number(document.getElementById("sim-spend").value),
    credit_limit: Number(document.getElementById("sim-limit").value),
    repayment: Number(document.getElementById("sim-repay").value),
    has_repayment_record: Number(document.getElementById("sim-has-repay").value),
    prior_breach_rate: Number(document.getElementById("sim-prior").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  document.getElementById("sim-prob-main").textContent = fmtPct(data.primary_probability);
  document.getElementById("sim-p-lr").textContent = fmtPct(data.predictions.logistic_regression);
  document.getElementById("sim-p-gb").textContent = fmtPct(data.predictions.gradient_boosting);
  document.getElementById("sim-p-rf").textContent = fmtPct(data.predictions.random_forest);
  document.getElementById("sim-action").textContent = data.recommended_action;

  const badge = document.getElementById("sim-tier-badge");
  const tierStyles = {
    CRITICAL: "bg-rose-500/20 text-rose-300 border border-rose-500/40",
    HIGH: "bg-amber-500/20 text-amber-300 border border-amber-500/40",
    MODERATE: "bg-sky-500/20 text-sky-300 border border-sky-500/40",
    LOW: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40",
  };
  badge.className = `rounded-full px-3 py-1 text-xs font-bold ${tierStyles[data.risk_tier]}`;
  badge.textContent = `${data.risk_tier} RISK`;

  const maxAbs = Math.max(...data.feature_contributions.map((c) => Math.abs(c.log_odds_impact)), 0.5);
  document.getElementById("sim-contrib-list").innerHTML = data.feature_contributions
    .map((c) => {
      const width = Math.min(100, (Math.abs(c.log_odds_impact) / maxAbs) * 100);
      const pos = c.log_odds_impact >= 0;
      return `
        <div>
          <div class="mb-1 flex justify-between text-xs">
            <span class="text-slate-300">${c.label}</span>
            <span class="font-mono-num font-bold ${pos ? "text-rose-400" : "text-emerald-400"}">${pos ? "+" : ""}${c.log_odds_impact.toFixed(3)} logit</span>
          </div>
          <div class="h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div class="h-full rounded-full ${pos ? "bg-rose-500" : "bg-emerald-500"}" style="width:${width}%"></div>
          </div>
        </div>`;
    })
    .join("");

  document.getElementById("sim-json-box").textContent = JSON.stringify(data, null, 2);
}

function renderOverviewCharts() {
  const trends = state.overview.monthly_trends;
  state.charts.trend = new Chart(document.getElementById("breachTrendChart").getContext("2d"), {
    type: "line",
    data: {
      labels: trends.map((t) => t.month),
      datasets: [
        {
          label: "Monthly Breach Rate (%)",
          data: trends.map((t) => Number((t.breach_rate * 100).toFixed(1))),
          borderColor: "#38bdf8",
          backgroundColor: "rgba(56, 189, 248, 0.14)",
          fill: true,
          tension: 0.25,
          pointRadius: 3.5,
          pointBackgroundColor: trends.map((t) => (t.split === "forecast" ? "#a78bfa" : t.split === "test" ? "#34d399" : "#38bdf8")),
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxRotation: 45, font: { size: 10 } }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { min: 0, max: 100, ticks: { color: "#94a3b8", callback: (v) => v + "%" }, grid: { color: "rgba(148,163,184,0.08)" } },
      },
    },
  });

  const mc = state.overview.model_comparison;
  const colors = ["#38bdf8", "#818cf8", "#34d399", "#64748b"];
  state.charts.budget = new Chart(document.getElementById("budgetCompareChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ["Budget 5", "Budget 10", "Budget 20"],
      datasets: mc.map((m, idx) => ({
        label: m.model_name,
        data: ["5", "10", "20"].map((b) => Number((m.budgets[b].precision_known * 100).toFixed(1))),
        backgroundColor: colors[idx],
        borderRadius: 6,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
        y: { min: 50, max: 100, ticks: { color: "#94a3b8", callback: (v) => v + "%" }, grid: { color: "rgba(148,163,184,0.08)" } },
      },
    },
  });
}

function renderArenaTab() {
  const mc = state.overview.model_comparison;
  const fmtB = (b) =>
    `<span class="font-mono-num"><strong class="text-emerald-400">${b.confirmed_breaches}</strong> / <span class="text-rose-400">${b.known_non_breaches}</span> / <span class="text-amber-300">${b.unknown_outcomes}</span> &bull; <strong class="text-white">${fmtPct(b.precision_known)}</strong></span>`;

  document.getElementById("arena-leaderboard-tbody").innerHTML = mc
    .map(
      (m) => `
    <tr class="${m.model_key === "baseline" ? "bg-slate-900/50" : ""}">
      <td class="px-4 py-3 font-bold ${m.model_key === "baseline" ? "text-slate-300" : "text-sky-300"}">${m.model_name}</td>
      <td class="font-mono-num px-3 py-3 text-right font-bold text-white">${m.roc_auc.toFixed(4)}</td>
      <td class="font-mono-num px-3 py-3 text-right text-slate-300">${m.pr_auc.toFixed(4)}</td>
      <td class="px-3 py-3 text-center">${fmtB(m.budgets["5"])}</td>
      <td class="px-3 py-3 text-center">${fmtB(m.budgets["10"])}</td>
      <td class="px-3 py-3 text-center">${fmtB(m.budgets["20"])}</td>
    </tr>`
    )
    .join("");

  const feats = state.overview.explainability.features;
  state.charts.coef = new Chart(document.getElementById("coefChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: feats.map((f) => f.feature),
      datasets: [
        {
          label: "Standardized Coefficient (Beta)",
          data: feats.map((f) => f.lr_coef),
          backgroundColor: feats.map((f) => (f.lr_coef >= 0 ? "#fb7185" : "#34d399")),
          borderRadius: 6,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
        y: { ticks: { color: "#e2e8f0", font: { size: 11 } }, grid: { display: false } },
      },
    },
  });

  const rec = state.overview.reconciliation;
  const cards = [
    ["Spend Total Reconciled", fmtINR2(rec.spend_total), "0.00 Variance (1,500 txns)"],
    ["Repayment Total Reconciled", fmtINR2(rec.repay_total), "0.00 Variance (1,500 txns)"],
    ["Customer-Month Rows", rec.customer_month_rows.toLocaleString(), `${rec.spend_active_rows} Spend + ${rec.repay_only_rows} Repay-only`],
    ["PII Audit Status", "0 Emails / Phones", "Project_2 & Curtomer_Info Excluded"],
  ];
  document.getElementById("recon-grid").innerHTML = cards
    .map(
      ([t, v, s]) => `
    <div class="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5">
      <div class="text-[11px] text-slate-400">${t}</div>
      <div class="font-mono-num mt-1 text-sm font-bold text-emerald-400">${v}</div>
      <div class="mt-0.5 text-[11px] text-slate-400">${s}</div>
    </div>`
    )
    .join("");

  document.getElementById("audit-sheets-tbody").innerHTML = state.overview.workbook_audit
    .map(
      (s) => `
    <tr>
      <td class="font-mono-num px-4 py-2.5 font-bold text-white">${s.sheet_name}</td>
      <td class="font-mono-num px-3 py-2.5 text-right">${s.rows.toLocaleString()}</td>
      <td class="font-mono-num px-3 py-2.5 text-right">${s.columns}</td>
      <td class="font-mono-num px-3 py-2.5 text-slate-400">${s.date_range}</td>
      <td class="px-3 py-2.5">
        <span class="rounded-md px-2 py-0.5 text-[11px] font-bold ${s.status === "USED" ? "bg-emerald-500/15 text-emerald-300" : "bg-amber-500/15 text-amber-300"}">${s.status}</span>
      </td>
      <td class="px-4 py-2.5 text-slate-300">${s.notes}</td>
    </tr>`
    )
    .join("");
}

document.addEventListener("DOMContentLoaded", init);