const FEATURES = ["Time", "Amount", ...Array.from({ length: 28 }, (_, i) => `V${i + 1}`)];
const STATUSES = ["New", "Reviewed", "Confirmed fraud", "False positive"];
const PAGE_META = {
  overview: ["FRAUDSHIELD · RISK INTELLIGENCE", "Console de surveillance", "Surveillez les transactions rejouées et les résultats du modèle.", "Prototype local"],
  monitoring: ["FRAUDSHIELD · FLUX", "Surveillance des transactions", "Rejeu pédagogique du jeu de test, enregistré dans SQLite.", "Rejeu simulé"],
  detection: ["FRAUDSHIELD · ANALYSE", "Analyse individuelle", "Évaluez une transaction avec le pipeline Spark sauvegardé.", "Modèle sauvegardé"],
  alerts: ["FRAUDSHIELD · REVUE", "Alertes et investigations", "Priorisez les prédictions à examiner et conservez les annotations de revue.", "Annotations manuelles"],
  history: ["FRAUDSHIELD · JOURNAL", "Historique des prédictions", "Retrouvez les analyses individuelles et leur historique de revue.", "Historique local"],
  insights: ["FRAUDSHIELD · DONNÉES", "Qualité et exploration", "Inspectez Silver, le déséquilibre de classes et les variables du modèle.", "Bronze · Silver · Gold"],
};

const state = {
  page: "overview",
  samples: [],
  historyRows: [],
  alerts: { stream: [], individual: [] },
  simulation: null,
  simulationStarting: false,
  simulationRunId: null,
  simulationTimer: null,
};

const byId = (id) => document.getElementById(id);
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));
const number = (value, digits = 0) => {
  const parsed = Number(value);
  return Number.isFinite(parsed)
    ? new Intl.NumberFormat("fr-FR", { maximumFractionDigits: digits }).format(parsed)
    : "—";
};
const percent = (value, digits = 1) => (
  Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(digits).replace(".", ",")} %` : "—"
);
const intervalPercent = (interval) => (
  Array.isArray(interval) && interval.length === 2
    ? `${percent(interval[0])}–${percent(interval[1])}`
    : "non estimable"
);
const shortId = (value) => {
  const text = String(value ?? "");
  return text.length > 18 ? `${text.slice(0, 8)}…${text.slice(-6)}` : text;
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload;
  try {
    payload = await response.json();
  } catch {
    throw new Error(`Réponse serveur illisible (${response.status}).`);
  }
  if (!response.ok) throw new Error(payload.error || `Erreur serveur (${response.status}).`);
  return payload;
}

function toast(message, error = false) {
  const region = byId("toast-region");
  const item = document.createElement("div");
  item.className = `toast${error ? " error" : ""}`;
  item.textContent = message;
  region.append(item);
  window.setTimeout(() => item.remove(), 4200);
}

function showNotice(message, type = "warning") {
  const item = document.createElement("div");
  item.className = `notice${type === "info" ? " info" : type === "error" ? " error" : ""}`;
  item.textContent = message;
  return item;
}

function metricCard(label, value, icon, foot = "") {
  return `<article class="metric-card">
    <div class="metric-label">${escapeHtml(label)}<span class="metric-icon">${escapeHtml(icon)}</span></div>
    <div class="metric-value">${escapeHtml(value)}</div>
    ${foot ? `<div class="metric-foot">${escapeHtml(foot)}</div>` : ""}
  </article>`;
}

function table(headers, rows, emptyMessage = "Aucun résultat à afficher.") {
  if (!rows.length) return `<div class="empty-state">${escapeHtml(emptyMessage)}</div>`;
  return `<table><thead><tr>${headers.map((header) => `<th>${escapeHtml(header)}</th>`).join("")}</tr></thead>
    <tbody>${rows.join("")}</tbody></table>`;
}

function setPage(page, updateHash = true) {
  if (!PAGE_META[page]) page = "overview";
  state.page = page;
  if (updateHash && location.hash !== `#${page}`) {
    location.hash = page;
    return;
  }
  document.querySelectorAll(".page-view").forEach((view) => view.classList.toggle("active", view.id === `view-${page}`));
  document.querySelectorAll(".nav-link").forEach((link) => {
    const active = link.dataset.page === page;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  const [eyebrow, title, description, badge] = PAGE_META[page];
  byId("page-eyebrow").textContent = eyebrow;
  byId("page-title").textContent = title;
  byId("page-description").textContent = description;
  byId("page-badge").textContent = badge;
  byId("breadcrumb-current").textContent = title;
  closeMobileNavigation(document.body.classList.contains("nav-open"));
  loadPage(page);
}

function closeMobileNavigation(returnFocus = false) {
  const wasOpen = document.body.classList.contains("nav-open");
  document.body.classList.remove("nav-open");
  byId("mobile-menu").setAttribute("aria-expanded", "false");
  byId("mobile-menu").setAttribute("aria-label", "Ouvrir la navigation");
  byId("mobile-menu").querySelector("span").textContent = "☰";
  byId("sidebar-backdrop").hidden = true;
  if (returnFocus && wasOpen) byId("mobile-menu").focus();
}

function toggleMobileNavigation() {
  const open = !document.body.classList.contains("nav-open");
  document.body.classList.toggle("nav-open", open);
  byId("mobile-menu").setAttribute("aria-expanded", String(open));
  byId("mobile-menu").setAttribute(
    "aria-label",
    open ? "Fermer la navigation" : "Ouvrir la navigation",
  );
  byId("mobile-menu").querySelector("span").textContent = open ? "×" : "☰";
  byId("sidebar-backdrop").hidden = !open;
}

async function loadPage(page) {
  try {
    if (page === "overview") await loadOverview();
    if (page === "monitoring") {
      await loadSimulation();
      if (state.simulationStarting || state.simulation?.run?.status === "running") {
        startSimulationPolling();
      } else {
        stopSimulationPolling();
      }
    } else {
      stopSimulationPolling();
    }
    if (page === "detection") await loadDetection();
    if (page === "alerts") await loadAlerts();
    if (page === "history") await loadHistory();
    if (page === "insights") await loadInsights();
  } catch (error) {
    toast(error.message, true);
  }
}

async function loadOverview() {
  const payload = await api("/api/overview");
  const notices = byId("global-notices");
  notices.replaceChildren(...payload.warnings.map((message) => showNotice(message)));
  if (payload.source && payload.source.type === "public_dataset") {
    notices.append(showNotice(
      `${payload.source.name} · ${number(payload.source.rows)} transactions préparées · ${payload.source.features} variables.`,
      "info",
    ));
  }
  const simulation = payload.simulation;
  const metrics = payload.metrics;
  renderTemporalBacktest(payload.temporal_backtest);
  byId("overview-run-label").textContent = metrics
    ? `Run ${shortId(metrics.training_run_id)} · seuil ${number(metrics.threshold, 2)}`
    : "Aucune évaluation actuelle";
  byId("overview-metrics").innerHTML = [
    metricCard("Transactions préparées", number(payload.source?.rows), "▤", payload.source?.name || "Aucune source disponible"),
    metricCard("Transactions rejouées", simulation?.current ? number(simulation.count) : "—", "⌁", simulation?.current ? `Run ${shortId(simulation.simulation_run_id)}` : "Aucun rejeu courant"),
    metricCard("Alertes prédites", simulation?.current ? number(simulation.alert_count) : "—", "⚑", simulation?.current ? percent(simulation.alert_rate) + " du lot" : "Pas de prédictions actuelles"),
    metricCard("Montant signalé", simulation?.current ? number(simulation.flagged_amount, 2) : "—", "◉", "Unités du dataset, sans devise"),
  ].join("");
  renderRiskBars(byId("overview-risk-bars"), simulation?.current ? simulation.risk_bands : [], "Aucun score de rejeu actuel.");

  if (!metrics) {
    byId("chosen-model").innerHTML = `<div class="empty-state">Aucune métrique actuelle. Exécutez la préparation puis l’entraînement.</div>`;
    byId("model-table").innerHTML = "";
    return;
  }
  const chosen = metrics.chosen_result;
  byId("chosen-model").innerHTML = `
    <div class="model-meta"><span class="pill teal">${escapeHtml(metrics.chosen)}</span><span class="pill">Seuil ${number(metrics.threshold, 2)}</span></div>
    <div class="model-score">
      <div class="mini-score"><span>Précision</span><strong>${percent(chosen.precision)}</strong></div>
      <div class="mini-score"><span>Rappel</span><strong>${percent(chosen.recall)}</strong></div>
      <div class="mini-score"><span>F1-score</span><strong>${percent(chosen.f1)}</strong></div>
    </div>
    <div class="metric-uncertainty">
      IC 95 % de Wilson — précision ${intervalPercent(chosen.precision_ci95)}; rappel ${intervalPercent(chosen.recall_ci95)}.
      Ces bornes binomiales ne capturent pas la variabilité temporelle.
    </div>
    <div class="model-meta">
      <span>${number(metrics.train_rows)} entraînement</span>
      <span>${number(metrics.test_rows)} test</span>
      <span>${metrics.fraud_count} fraudes dans le test</span>
    </div>`;
  byId("model-table").innerHTML = table(
    ["Modèle", "Seuil", "Précision", "Rappel", "F1-score", "ROC-AUC", "PR-AUC", "Test"],
    metrics.results.map((item) => `<tr>
      <td><strong>${escapeHtml(item.model)}</strong>${item.model === metrics.chosen ? ' <span class="pill teal">retenu</span>' : ""}</td>
      <td>${number(item.threshold, 2)}</td><td>${percent(item.precision)}</td><td>${percent(item.recall)}</td>
      <td>${percent(item.f1)}</td><td>${number(item.roc_auc, 3)}</td><td>${number(item.pr_auc, 3)}</td><td>${number(item.true_positives + item.false_negatives)} fraudes</td>
    </tr>`),
    "Aucune métrique actuelle.",
  );
  if (simulation && !simulation.current && simulation.error) {
    notices.append(showNotice(simulation.error, "warning"));
  }
}

function renderTemporalBacktest(backtest) {
  const summary = byId("backtest-summary");
  const tableElement = byId("backtest-table");
  if (!backtest) {
    summary.innerHTML = `<div class="empty-state">Aucun backtest multi-périodes. Exécutez <code>python -m fraudshield.backtest</code>.</div>`;
    tableElement.innerHTML = "";
    return;
  }
  if (!backtest.current) {
    summary.innerHTML = `<div class="notice">${escapeHtml(backtest.error || "Le backtest est périmé.")}</div>`;
    tableElement.innerHTML = "";
    return;
  }

  const f1 = backtest.stability?.f1;
  const recall = backtest.stability?.recall;
  summary.innerHTML = `<div class="backtest-summary">
    <span>${number(backtest.folds)} périodes · ${escapeHtml(backtest.model)}</span>
    <strong>F1 moyen ${percent(f1?.mean)} · plage ${percent(f1?.minimum)}–${percent(f1?.maximum)}</strong>
    <span>Rappel moyen ${percent(recall?.mean)} · plage ${percent(recall?.minimum)}–${percent(recall?.maximum)}</span>
  </div>
  <p class="backtest-note">Chaque période est évaluée sur des transactions futures. Le modèle est réentraîné sur l’historique disponible et le seuil choisi sur la validation précédente; l’écart entre périodes signale une instabilité possible, pas une preuve de dérive des variables.</p>`;
  tableElement.innerHTML = table(
    ["Période test", "Time (relatif)", "Lignes / fraudes", "Taux fraude", "Seuil", "Précision", "Rappel", "F1", "PR-AUC"],
    (backtest.periods || []).map((period) => `<tr>
      <td><strong>Période ${number(period.period)}</strong></td>
      <td>${number(period.test_start_exclusive, 2)} – ${number(period.test_end_inclusive, 2)}</td>
      <td>${number(period.test_rows)} / ${number(period.test_frauds)}</td>
      <td>${percent(period.test_frauds / period.test_rows, 2)}</td>
      <td>${number(period.metrics.threshold, 2)}</td>
      <td>${percent(period.metrics.precision)}</td><td>${percent(period.metrics.recall)}</td>
      <td>${percent(period.metrics.f1)}</td><td>${number(period.metrics.pr_auc, 3)}</td>
    </tr>`),
    "Aucune période évaluée.",
  );
}

function renderRiskBars(element, rows, emptyMessage) {
  if (!rows.length) {
    element.innerHTML = `<div class="empty-state">${escapeHtml(emptyMessage)}</div>`;
    return;
  }
  const maximum = Math.max(...rows.map((row) => row.count), 1);
  element.innerHTML = rows.map((row) => `
    <div class="risk-row"><span>${escapeHtml(row.label)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, row.count / maximum * 100)}%"></div></div>
      <strong>${number(row.count)}</strong>
    </div>`).join("");
}

async function loadSimulation() {
  const payload = await api("/api/simulation");
  const run = payload.run;
  const start = byId("start-simulation");
  const stop = byId("stop-simulation");
  if (!run) {
    state.simulation = null;
    state.simulationStarting = Boolean(payload.starting);
    state.simulationRunId = null;
    byId("threshold-explorer").value = "0.60";
    updateThresholdExplorer();
    byId("simulation-summary").innerHTML = payload.starting
      ? `<div class="empty-state">Préparation du rejeu en cours. Les premières transactions apparaîtront dès que Spark aura chargé le modèle.</div>`
      : payload.error
        ? `<div class="notice error">${escapeHtml(payload.error)}</div>`
        : `<div class="empty-state">Aucun rejeu enregistré. Démarrez une simulation pour créer des événements locaux.</div>`;
    byId("simulation-chart").replaceChildren();
    byId("simulation-table").innerHTML = "";
    start.disabled = state.simulationStarting;
    stop.disabled = !state.simulationStarting;
    return;
  }
  state.simulationStarting = false;
  const running = run.status === "running";
  start.disabled = running;
  stop.disabled = !running;
  const statusText = run.status === "running" ? "Rejeu en cours" : run.status === "completed" ? "Rejeu terminé" : "Rejeu interrompu";
  byId("simulation-summary").innerHTML = `<div class="panel run-summary">
    <div class="run-state"><span class="status-dot"></span><strong>${statusText}</strong></div>
    <div class="run-state">Événements : <strong>${number(run.processed_count)}</strong></div>
    <div class="run-state">Alertes prédites : <strong>${number(payload.alert_count)}</strong></div>
    <div class="run-state">Montant signalé : <strong>${number(payload.flagged_amount, 2)}</strong></div>
    <div class="model-meta"><span class="pill">Simulation ${shortId(run.simulation_run_id)}</span><span class="pill">Modèle ${shortId(run.training_run_id)}</span></div>
    ${run.error_message ? `<div class="notice error">${escapeHtml(run.error_message)}</div>` : ""}
  </div>`;
  if (state.simulationRunId !== run.simulation_run_id) {
    state.simulationRunId = run.simulation_run_id;
    byId("threshold-explorer").value = payload.events.length
      ? String(payload.events[0].threshold)
      : "0.60";
  }
  state.simulation = payload;
  updateThresholdExplorer();
  const recent = payload.events.slice(-80);
  const maxScore = Math.max(...recent.map((row) => Number(row.risk_score)), .01);
  byId("simulation-chart").innerHTML = recent.map((row) => `
    <span class="spark-bar${row.prediction ? " alert" : ""}" title="Index ${row.transaction_index} · score ${percent(row.risk_score, 2)}" style="height:${Math.max(4, Number(row.risk_score) / maxScore * 84)}%"></span>`).join("");
  renderSimulationEvents(payload.events, Number(byId("threshold-explorer").value));
}

function renderSimulationEvents(events, threshold) {
  byId("simulation-table").innerHTML = table(
    ["Index", "Heure transaction", "Montant", "Score", "Prédiction enregistrée", "Au seuil exploré", "Seuil modèle", "Reçu (UTC)"],
    events.slice(-100).reverse().map((row) => `<tr>
      <td>${number(row.transaction_index)}</td><td>${number(row.transaction_time, 2)}</td><td>${number(row.amount, 2)}</td>
      <td>${percent(row.risk_score, 2)}</td><td><span class="pill ${row.prediction ? "red" : ""}">${row.prediction ? "Alerte" : "Normale"}</span></td>
      <td><span class="pill ${Number(row.risk_score) >= threshold ? "red" : ""}">${Number(row.risk_score) >= threshold ? "Alerte" : "Normale"}</span></td>
      <td>${number(row.threshold, 2)}</td><td>${escapeHtml(row.received_at_utc)}</td>
    </tr>`),
    "En attente du premier événement.",
  );
}

function updateThresholdExplorer() {
  const threshold = Number(byId("threshold-explorer").value);
  byId("threshold-value").textContent = threshold.toFixed(2).replace(".", ",");
  const events = state.simulation?.events || [];
  const alerts = events.filter((row) => Number(row.risk_score) >= threshold);
  byId("threshold-alert-count").textContent = number(alerts.length);
  byId("threshold-amount").textContent = number(
    alerts.reduce((total, row) => total + Number(row.amount), 0),
    2,
  );
  if (state.page === "monitoring" && state.simulation) {
    renderSimulationEvents(events, threshold);
  }
}

byId("threshold-explorer").addEventListener("input", updateThresholdExplorer);

function startSimulationPolling() {
  stopSimulationPolling();
  state.simulationTimer = window.setInterval(() => {
    if (state.page === "monitoring") {
      loadSimulation().then(() => {
        if (!state.simulationStarting && state.simulation?.run?.status !== "running") {
          stopSimulationPolling();
        }
      }).catch((error) => toast(error.message, true));
    }
  }, 1400);
}

function stopSimulationPolling() {
  if (state.simulationTimer) window.clearInterval(state.simulationTimer);
  state.simulationTimer = null;
}

byId("simulation-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = byId("start-simulation");
  button.disabled = true;
  try {
    const result = await api("/api/simulation/start", {
      method: "POST",
      body: JSON.stringify({
        limit: Number(byId("simulation-limit").value),
        interval: Number(byId("simulation-interval").value),
      }),
    });
    toast(`Rejeu démarré · ${shortId(result.simulation_run_id)}`);
    state.simulationStarting = true;
    await loadSimulation();
    startSimulationPolling();
  } catch (error) {
    button.disabled = false;
    toast(error.message, true);
  }
});

byId("stop-simulation").addEventListener("click", async () => {
  try {
    await api("/api/simulation/stop", { method: "POST", body: "{}" });
    toast("Rejeu arrêté.");
    await loadSimulation();
  } catch (error) {
    toast(error.message, true);
  }
});

async function loadDetection() {
  const mode = byId("input-mode").value;
  const manual = mode === "Manual Input";
  byId("sample-controls").hidden = manual;
  byId("manual-controls").hidden = !manual;
  byId("prediction-result").replaceChildren();
  if (manual) {
    ensureManualFields();
    return;
  }
  const payload = await api("/api/samples?limit=200");
  state.samples = payload.rows;
  byId("sample-source").textContent = payload.source_type === "synthetic_demo"
    ? "Source : jeu de démonstration synthétique"
    : `Source publique : ${payload.source_file || "dataset Credit Card Fraud Detection"}`;
  byId("sample-select").innerHTML = state.samples.map((row) =>
    `<option value="${row.index}">Transaction ${row.index} · montant ${number(row.values.Amount, 2)}</option>`,
  ).join("");
  updateSamplePreview();
}

function ensureManualFields() {
  if (byId("manual-fields").childElementCount) return;
  byId("manual-fields").innerHTML = FEATURES.map((feature) => {
    const value = feature === "Time" ? "120" : feature === "Amount" ? "2500" : feature === "V1" ? "-1.35" : feature === "V2" ? "0.45" : "";
    return `<label>${feature}<input name="${feature}" type="number" step="any" ${feature === "Time" || feature === "Amount" ? 'min="0"' : ""} value="${value}" ${feature === "Time" || feature === "Amount" ? "required" : ""}></label>`;
  }).join("");
}

function updateSamplePreview() {
  const selected = state.samples.find((row) => String(row.index) === byId("sample-select").value);
  if (!selected) {
    byId("sample-preview").innerHTML = `<div class="empty-state">Aucun échantillon Silver disponible.</div>`;
    return;
  }
  const entries = ["Time", "Amount", "V1", "V2", "V3"].map((feature) =>
    `<span class="pill">${feature} <strong>&nbsp;${number(selected.values[feature], 3)}</strong></span>`,
  );
  entries.push(`<span class="pill teal">30 variables prêtes</span>`);
  byId("sample-preview").innerHTML = entries.join("");
}

byId("input-mode").addEventListener("change", () => loadDetection().catch((error) => toast(error.message, true)));
byId("sample-select").addEventListener("change", updateSamplePreview);

byId("prediction-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = byId("predict-button");
  button.disabled = true;
  let values;
  const mode = byId("input-mode").value;
  if (mode === "Dataset Sample") {
    const selected = state.samples.find((row) => String(row.index) === byId("sample-select").value);
    values = selected?.values;
  } else {
    values = Object.fromEntries([...byId("manual-fields").querySelectorAll("input")].map((input) => [
      input.name,
      input.value === "" ? null : Number(input.value),
    ]));
  }
  try {
    const result = await api("/api/infer", { method: "POST", body: JSON.stringify({ mode, values }) });
    renderPredictionResult(result);
    toast("Analyse terminée et enregistrée dans l’historique.");
  } catch (error) {
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
});

function renderPredictionResult(payload) {
  const result = payload.result;
  const alert = result.prediction === 1;
  const explanation = payload.explanation;
  const detailTable = (rows, first, second, digits) => table(
    [first, second],
    rows.map((row) => `<tr><td>${escapeHtml(row.feature)}</td><td>${number(row[digits], 5)}</td></tr>`),
    "Aucune donnée d’explicabilité.",
  );
  byId("prediction-result").innerHTML = `<article class="result-card ${alert ? "alert-result" : "normal-result"}">
    <div class="result-top"><div><h3>${alert ? "Alerte prédite · revue recommandée" : "Prédiction normale au seuil courant"}</h3>
      <p>Cette décision est une sortie du modèle et ne confirme pas une fraude.</p></div>
      <span class="pill ${alert ? "red" : "teal"}">${escapeHtml(result.risk_level)}</span>
    </div>
    <div class="result-metrics">
      <div class="result-metric"><span>Probabilité estimée</span><strong>${percent(result.probability, 2)}</strong></div>
      <div class="result-metric"><span>Seuil de décision</span><strong>${percent(result.threshold, 0)}</strong></div>
      <div class="result-metric"><span>Modèle</span><strong>${escapeHtml(result.model_name)}</strong></div>
      <div class="result-metric"><span>Montant · unités dataset</span><strong>${number(payload.amount, 2)}</strong></div>
    </div>
    <div class="progress-track"><div class="progress-fill" style="width:${Math.max(0, Math.min(100, result.probability * 100))}%"></div></div>
    <p class="footnote">ID ${escapeHtml(payload.prediction_id)} · version ${escapeHtml(result.model_version)}</p>
    <details><summary>Explicabilité indicative · non causale</summary>
      <p class="footnote">${escapeHtml(explanation.note)} Méthode : ${escapeHtml(explanation.global_method)}.</p>
      <div class="explanation-grid">
        <div><h3>Importance globale</h3>${detailTable(explanation.global_importance, "Variable", "Importance", "importance")}</div>
        <div><h3>Sensibilité locale</h3>${detailTable(explanation.local_sensitivity, "Variable", "Variation vs moyenne", "probability_change_vs_mean")}</div>
      </div>
    </details>
  </article>`;
}

async function loadHistory() {
  if (!byId("history-status").options.length) {
    byId("history-status").innerHTML = `<option value="All">Tous</option>${STATUSES.map((status) => `<option>${escapeHtml(status)}</option>`).join("")}`;
  }
  const params = new URLSearchParams({
    q: byId("history-query").value,
    status: byId("history-status").value || "All",
    predicted: byId("history-predicted").value,
    minimum: byId("history-minimum").value || "0",
  });
  const payload = await api(`/api/predictions?${params}`);
  state.historyRows = payload.rows;
  byId("history-table").innerHTML = table(
    ["Date (UTC)", "ID de prédiction", "Montant", "Probabilité", "Décision", "Modèle", "Revue", ""],
    state.historyRows.map((row) => `<tr>
      <td>${escapeHtml(row.predicted_at_utc)}</td><td class="mono" title="${escapeHtml(row.prediction_id)}">${escapeHtml(shortId(row.prediction_id))}</td>
      <td>${number(row.amount, 2)}</td><td>${percent(row.probability, 2)}</td><td><span class="pill ${row.prediction ? "red" : ""}">${row.prediction ? "Alerte prédite" : "Normale"}</span></td>
      <td>${escapeHtml(row.model_name)}</td><td>${escapeHtml(row.investigation_status)}</td>
      <td><button class="button button-quiet" data-history-id="${escapeHtml(row.prediction_id)}">Examiner</button></td></tr>`),
    "Aucune prédiction ne correspond à ces filtres.",
  );
  document.querySelectorAll("[data-history-id]").forEach((button) => button.addEventListener("click", () => {
    const row = state.historyRows.find((item) => item.prediction_id === button.dataset.historyId);
    if (row) renderPredictionReviewForm(row, "history-review-form", "prediction-review-history");
  }));
}

byId("history-filters").addEventListener("submit", (event) => {
  event.preventDefault();
  loadHistory().catch((error) => toast(error.message, true));
});

function renderPredictionReviewForm(row, formId, historyId) {
  byId(formId).innerHTML = `<form class="review-form" id="prediction-review-form">
    <label>Statut<select name="status">${STATUSES.map((status) => `<option ${status === row.investigation_status ? "selected" : ""}>${escapeHtml(status)}</option>`).join("")}</select></label>
    <label>Note de revue<textarea name="notes" maxlength="4000" placeholder="Note facultative">${escapeHtml(row.analyst_notes || "")}</textarea></label>
    <button class="button button-primary" type="submit">Enregistrer la revue</button>
  </form>`;
  byId("prediction-review-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = event.currentTarget;
    const data = Object.fromEntries(new FormData(form));
    try {
      const response = await api(`/api/predictions/${encodeURIComponent(row.prediction_id)}/review`, {
        method: "POST", body: JSON.stringify(data),
      });
      renderReviewHistory(response.reviews, historyId);
      toast("Revue enregistrée dans le journal.");
      await loadHistory();
    } catch (error) { toast(error.message, true); }
  });
  api(`/api/predictions/${encodeURIComponent(row.prediction_id)}/reviews`)
    .then((response) => renderReviewHistory(response.reviews, historyId))
    .catch((error) => toast(error.message, true));
}

function renderReviewHistory(rows, targetId) {
  byId(targetId).innerHTML = rows.length
    ? `<h3 class="review-heading">Historique des revues</h3>${table(
      ["Enregistré le (UTC)", "Statut précédent", "Nouveau statut", "Note"],
      rows.map((row) => `<tr><td>${escapeHtml(row.reviewed_at_utc)}</td><td>${escapeHtml(row.previous_status)}</td><td>${escapeHtml(row.new_status)}</td><td>${escapeHtml(row.analyst_notes)}</td></tr>`),
    )}`
    : `<p class="footnote">Aucune revue enregistrée pour cette prédiction.</p>`;
}

async function loadAlerts() {
  const payload = await api("/api/alerts");
  state.alerts = payload;
  renderAlertTable("stream", payload.stream);
  renderAlertTable("individual", payload.individual);
}

function renderAlertTable(kind, rows) {
  const isStream = kind === "stream";
  const tableId = isStream ? "stream-alert-table" : "individual-alert-table";
  const formId = isStream ? "stream-review-form" : "individual-review-form";
  const historyId = isStream ? "stream-review-history" : "individual-review-history";
  const idKey = isStream ? "event_id" : "prediction_id";
  const scoreKey = isStream ? "risk_score" : "probability";
  const headers = isStream
    ? ["Reçu (UTC)", "Index", "Montant", "Risque", "Seuil", "Statut", ""]
    : ["Prédit (UTC)", "ID", "Montant", "Risque", "Seuil", "Modèle", "Statut", ""];
  byId(tableId).innerHTML = table(
    headers,
    rows.map((row) => `<tr>
      <td>${escapeHtml(isStream ? row.received_at_utc : row.predicted_at_utc)}</td>
      <td class="mono">${escapeHtml(isStream ? String(row.transaction_index) : shortId(row.prediction_id))}</td>
      <td>${number(row.amount, 2)}</td><td>${percent(row[scoreKey], 2)}</td><td>${number(row.threshold, 2)}</td>
      ${isStream ? "" : `<td>${escapeHtml(row.model_name)}</td>`}
      <td>${escapeHtml(row.investigation_status)}</td>
      <td><button class="button button-quiet" data-alert-kind="${kind}" data-alert-id="${escapeHtml(row[idKey])}">Examiner</button></td></tr>`),
    "Aucune alerte prédite dans cette catégorie.",
  );
  document.querySelectorAll(`[data-alert-kind="${kind}"]`).forEach((button) => button.addEventListener("click", () => {
    const selected = rows.find((row) => row[idKey] === button.dataset.alertId);
    if (selected) renderAlertReview(selected, kind, formId, historyId);
  }));
}

function renderAlertReview(row, kind, formId, historyId) {
  const isStream = kind === "stream";
  const recordId = isStream ? row.event_id : row.prediction_id;
  const endpoint = isStream ? "stream-events" : "predictions";
  byId(formId).innerHTML = `<form class="review-form" id="alert-review-form">
    <label>Statut<select name="status">${STATUSES.map((status) => `<option ${status === row.investigation_status ? "selected" : ""}>${escapeHtml(status)}</option>`).join("")}</select></label>
    <label>Note de revue<textarea name="notes" maxlength="4000" placeholder="Note facultative">${escapeHtml(row.analyst_notes || "")}</textarea></label>
    <button class="button button-primary" type="submit">Enregistrer la revue</button>
  </form>`;
  byId("alert-review-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(event.currentTarget));
    try {
      const response = await api(`/api/${endpoint}/${encodeURIComponent(recordId)}/review`, {
        method: "POST", body: JSON.stringify(data),
      });
      renderReviewHistory(response.reviews, historyId);
      toast("Annotation enregistrée.");
      await loadAlerts();
    } catch (error) { toast(error.message, true); }
  });
  api(`/api/${endpoint}/${encodeURIComponent(recordId)}/reviews`)
    .then((response) => renderReviewHistory(response.reviews, historyId))
    .catch((error) => toast(error.message, true));
}

async function loadInsights() {
  if (!byId("feature-select").options.length) {
    byId("feature-select").innerHTML = FEATURES.map((feature) => `<option>${feature}</option>`).join("");
  }
  const payload = await api(`/api/insights?feature=${encodeURIComponent(byId("feature-select").value || "Amount")}`);
  byId("data-metrics").innerHTML = [
    metricCard("Source", payload.source || "—", "▤", payload.source_type || ""),
    metricCard("Lignes Silver", number(payload.rows), "▦", `${number(payload.duplicates_removed)} doublons retirés`),
    metricCard("Aperçu analysé", number(payload.sample_rows), "◷", `Variable ${payload.feature}`),
  ].join("");
  const classes = Object.entries(payload.class_distribution || {}).map(([label, count]) => ({
    label: label === "1" ? "Fraude (cible)" : "Légitime (cible)",
    count: Number(count),
  }));
  renderRiskBars(byId("class-bars"), classes, "Aucune distribution de classes disponible.");
  renderRiskBars(byId("feature-bars"), payload.distribution, "Aucune valeur à représenter.");
  const summaryNames = {
    mean: "Moyenne", std: "Écart-type", min: "Minimum", "25%": "Q1", "50%": "Médiane", "75%": "Q3", max: "Maximum",
  };
  byId("feature-summary").innerHTML = Object.entries(payload.summary)
    .filter(([key]) => summaryNames[key])
    .map(([key, value]) => `<div class="stat-item"><span>${summaryNames[key]}</span><strong>${number(value, 3)}</strong></div>`)
    .join("");
}

byId("feature-select").addEventListener("change", () => loadInsights().catch((error) => toast(error.message, true)));
byId("refresh-button").addEventListener("click", () => loadPage(state.page).catch((error) => toast(error.message, true)));
byId("mobile-menu").addEventListener("click", toggleMobileNavigation);
byId("sidebar-backdrop").addEventListener("click", () => closeMobileNavigation(true));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeMobileNavigation(true);
});
document.querySelectorAll(".nav-link").forEach((link) => link.addEventListener("click", () => setPage(link.dataset.page)));
window.addEventListener("hashchange", () => setPage(location.hash.slice(1), false));

setPage(location.hash.slice(1) || "overview", false);
