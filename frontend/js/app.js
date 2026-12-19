/**
 * Urban Air Quality Pattern and Risk Analyzer
 * Core Frontend Application Logic & Chart.js Controllers
 */

const API_BASE = window.location.origin.includes("http") ? "" : "http://localhost:8000";

const State = {
  cities: [],
  currentCity: "Delhi",
  startDate: null,
  endDate: null,
  activeTab: "overview",
  historyData: null,
  currentPrediction: null,
  multiCityData: null,
  metricsData: null,
  charts: {
    historical: null,
    pollutants: null,
    multiCity: null,
    featureImportance: null,
    modelMetrics: null
  }
};

// CPCB Category Color Palette
const CPCB_COLORS = {
  "Good": "#10b981",
  "Satisfactory": "#22c55e",
  "Moderate": "#f59e0b",
  "Poor": "#f97316",
  "Very Poor": "#ef4444",
  "Severe": "#7f1d1d"
};

// --- DOM Elements ---
const elements = {
  citySelect: document.getElementById("citySelect"),
  startDateInput: document.getElementById("startDateInput"),
  endDateInput: document.getElementById("endDateInput"),
  applyDateBtn: document.getElementById("applyDateBtn"),
  resetDateBtn: document.getElementById("resetDateBtn"),
  loadingOverlay: document.getElementById("loadingOverlay"),
  systemStatus: document.getElementById("systemStatus"),
  exportCurrentCsvBtn: document.getElementById("exportCurrentCsvBtn"),
  exportForecastCsvBtn: document.getElementById("exportForecastCsvBtn")
};

// --- Initialization ---
document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  setupEventListeners();
  await checkHealth();
  await loadCities();
  await switchCity(State.currentCity);
  loadModelMetrics();
});

// --- Navigation Tabs ---
function setupNavigation() {
  const navItems = document.querySelectorAll(".nav-item");
  navItems.forEach(item => {
    item.addEventListener("click", e => {
      e.preventDefault();
      const targetTab = item.getAttribute("data-tab");
      navItems.forEach(n => n.classList.remove("active"));
      item.classList.add("active");

      document.querySelectorAll(".view-section").forEach(sec => sec.classList.remove("active"));
      const activeSection = document.getElementById(targetTab);
      if (activeSection) {
        activeSection.classList.add("active");
        State.activeTab = targetTab;

        if (targetTab === "multicity" && !State.multiCityData) {
          loadMultiCityForecasts();
        } else if (targetTab === "models" && !State.metricsData) {
          loadModelMetrics();
        }
      }
    });
  });
}

// --- Event Listeners ---
function setupEventListeners() {
  if (elements.citySelect) {
    elements.citySelect.addEventListener("change", e => {
      switchCity(e.target.value);
    });
  }

  if (elements.applyDateBtn) {
    elements.applyDateBtn.addEventListener("click", () => {
      State.startDate = elements.startDateInput.value || null;
      State.endDate = elements.endDateInput.value || null;
      loadCityData(State.currentCity);
    });
  }

  if (elements.resetDateBtn) {
    elements.resetDateBtn.addEventListener("click", () => {
      elements.startDateInput.value = "";
      elements.endDateInput.value = "";
      State.startDate = null;
      State.endDate = null;
      loadCityData(State.currentCity);
    });
  }

  // Preset date buttons
  document.querySelectorAll(".btn-preset").forEach(btn => {
    btn.addEventListener("click", () => {
      const days = parseInt(btn.getAttribute("data-days"), 10);
      applyPresetDateRange(days);
    });
  });

  // Simulator Form
  const simForm = document.getElementById("simulatorForm");
  if (simForm) {
    simForm.addEventListener("submit", e => {
      e.preventDefault();
      runCustomSimulation();
    });
  }

  // CSV Exports
  if (elements.exportCurrentCsvBtn) {
    elements.exportCurrentCsvBtn.addEventListener("click", () => {
      const url = `${API_BASE}/api/export/csv?export_type=historical&city=${encodeURIComponent(State.currentCity)}`;
      window.open(url, "_blank");
    });
  }

  if (elements.exportForecastCsvBtn) {
    elements.exportForecastCsvBtn.addEventListener("click", () => {
      const url = `${API_BASE}/api/export/csv?export_type=forecast`;
      window.open(url, "_blank");
    });
  }
}

function applyPresetDateRange(days) {
  if (!State.historyData || !State.historyData.records.length) return;
  const records = State.historyData.records;
  const maxDateStr = records[records.length - 1].date;
  const maxDate = new Date(maxDateStr);

  const minDate = new Date(maxDate);
  minDate.setDate(minDate.getDate() - days);

  const startFormatted = minDate.toISOString().split("T")[0];
  elements.startDateInput.value = startFormatted;
  elements.endDateInput.value = maxDateStr;

  State.startDate = startFormatted;
  State.endDate = maxDateStr;
  loadCityData(State.currentCity);
}

// --- Loading State ---
function showLoading(msg = "Loading analysis data...") {
  if (elements.loadingOverlay) {
    const textEl = elements.loadingOverlay.querySelector(".loading-text");
    if (textEl) textEl.textContent = msg;
    elements.loadingOverlay.classList.add("active");
  }
}

function hideLoading() {
  if (elements.loadingOverlay) {
    elements.loadingOverlay.classList.remove("active");
  }
}

// --- Health Check ---
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    if (!res.ok) throw new Error("Health check failed");
    const data = await res.json();
    if (elements.systemStatus) {
      elements.systemStatus.innerHTML = `
        <span class="status-dot"></span>
        <span>Dual Models Active (RF + LSTM)</span>
      `;
    }
  } catch (err) {
    console.error("Health check error:", err);
    if (elements.systemStatus) {
      elements.systemStatus.innerHTML = `
        <span class="status-dot" style="background:#ef4444;box-shadow:0 0 8px #ef4444"></span>
        <span style="color:#f87171">Backend Disconnected</span>
      `;
    }
  }
}

// --- Load Cities ---
async function loadCities() {
  try {
    const res = await fetch(`${API_BASE}/api/cities`);
    if (!res.ok) throw new Error("Failed to load cities");
    const data = await res.json();
    State.cities = data.cities;

    if (elements.citySelect) {
      elements.citySelect.innerHTML = "";
      State.cities.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c.city;
        opt.textContent = `${c.city} (${c.latest_bucket})`;
        if (c.city === State.currentCity) opt.selected = true;
        elements.citySelect.appendChild(opt);
      });
    }
  } catch (err) {
    console.error("Load cities error:", err);
  }
}

// --- Switch City ---
async function switchCity(cityName) {
  State.currentCity = cityName;
  if (elements.citySelect && elements.citySelect.value !== cityName) {
    elements.citySelect.value = cityName;
  }
  showLoading(`Loading air quality models for ${cityName}...`);
  await Promise.all([
    loadCityData(cityName),
    loadNextDayPrediction(cityName)
  ]);
  hideLoading();
}

// --- Load City Data ---
async function loadCityData(cityName) {
  try {
    let url = `${API_BASE}/api/historical?city=${encodeURIComponent(cityName)}&limit=800`;
    if (State.startDate) url += `&start_date=${State.startDate}`;
    if (State.endDate) url += `&end_date=${State.endDate}`;

    const res = await fetch(url);
    if (!res.ok) throw new Error("Historical data fetch failed");
    const data = await res.json();
    State.historyData = data;

    renderCityOverview(data);
    renderHistoricalChart(data);
    renderPollutantChart(data);
  } catch (err) {
    console.error("Load city data error:", err);
  }
}

// --- Load Next Day Prediction ---
async function loadNextDayPrediction(cityName) {
  try {
    const res = await fetch(`${API_BASE}/api/predict/next-day`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city: cityName })
    });
    if (!res.ok) throw new Error("Prediction API call failed");
    const pred = await res.json();
    State.currentPrediction = pred;
    renderPredictionCards(pred);
    renderLookbackTable(pred.lookback_history);
    populateSimulatorDefaults(pred);
  } catch (err) {
    console.error("Prediction error:", err);
  }
}

// --- Render Overview Cards ---
function renderCityOverview(data) {
  const records = data.records;
  if (!records || !records.length) return;
  const latest = records[records.length - 1];

  // Update Section Headers
  const cityHeaderEl = document.getElementById("activeCityHeader");
  if (cityHeaderEl) {
    cityHeaderEl.textContent = `${data.city} Air Quality Profile`;
  }
  const dateSubheaderEl = document.getElementById("activeDateSubheader");
  if (dateSubheaderEl) {
    dateSubheaderEl.textContent = `Historical baseline reading: ${latest.date} | Season: ${latest.season} | Range: ${data.total_in_range} days analyzed`;
  }

  // 1. Current PM2.5 Card
  const currentPm25El = document.getElementById("kpiCurrentPm25");
  if (currentPm25El) currentPm25El.textContent = latest.pm25;

  // 2. Current AQI Card
  const currentAqiEl = document.getElementById("kpiCurrentAqi");
  const aqiBadgeEl = document.getElementById("kpiCurrentAqiBadge");
  if (currentAqiEl) currentAqiEl.textContent = latest.aqi;
  if (aqiBadgeEl) {
    aqiBadgeEl.textContent = latest.aqi_bucket;
    const catColor = CPCB_COLORS[latest.aqi_bucket] || "#f59e0b";
    aqiBadgeEl.style.backgroundColor = `${catColor}25`;
    aqiBadgeEl.style.color = catColor;
    aqiBadgeEl.style.border = `1px solid ${catColor}60`;
  }

  // 3. Multi-pollutant Chips
  const chipFields = [
    { id: "chipNO", key: "no", unit: "ug/m3" },
    { id: "chipNO2", key: "no2", unit: "ug/m3" },
    { id: "chipNOx", key: "nox", unit: "ppb" },
    { id: "chipCO", key: "co", unit: "mg/m3" },
    { id: "chipSO2", key: "so2", unit: "ug/m3" },
    { id: "chipO3", key: "o3", unit: "ug/m3" },
    { id: "chipBenzene", key: "benzene", unit: "ug/m3" },
    { id: "chipToluene", key: "toluene", unit: "ug/m3" }
  ];

  chipFields.forEach(f => {
    const el = document.getElementById(f.id);
    if (el) el.textContent = `${latest[f.key]} ${f.unit}`;
  });
}

// --- Render Prediction Cards ---
function renderPredictionCards(pred) {
  // RF Card
  const rfPm25El = document.getElementById("kpiRfPm25");
  const rfBadgeEl = document.getElementById("kpiRfBadge");
  const rfDeltaEl = document.getElementById("kpiRfDelta");
  if (rfPm25El) rfPm25El.textContent = pred.random_forest.predicted_pm25;
  if (rfBadgeEl) {
    rfBadgeEl.textContent = `AQI ${pred.random_forest.predicted_aqi} (${pred.random_forest.category})`;
    rfBadgeEl.style.backgroundColor = `${pred.random_forest.color}25`;
    rfBadgeEl.style.color = pred.random_forest.color;
    rfBadgeEl.style.border = `1px solid ${pred.random_forest.color}60`;
  }
  if (rfDeltaEl) {
    const d = pred.random_forest.delta_from_today;
    rfDeltaEl.textContent = `${d >= 0 ? "+" : ""}${d} ug/m3 vs today`;
    rfDeltaEl.style.color = d > 0 ? "#f87171" : "#34d399";
  }

  // LSTM Card
  const lstmPm25El = document.getElementById("kpiLstmPm25");
  const lstmBadgeEl = document.getElementById("kpiLstmBadge");
  const lstmDeltaEl = document.getElementById("kpiLstmDelta");
  if (lstmPm25El) lstmPm25El.textContent = pred.lstm.predicted_pm25;
  if (lstmBadgeEl) {
    lstmBadgeEl.textContent = `AQI ${pred.lstm.predicted_aqi} (${pred.lstm.category})`;
    lstmBadgeEl.style.backgroundColor = `${pred.lstm.color}25`;
    lstmBadgeEl.style.color = pred.lstm.color;
    lstmBadgeEl.style.border = `1px solid ${pred.lstm.color}60`;
  }
  if (lstmDeltaEl) {
    const d = pred.lstm.delta_from_today;
    lstmDeltaEl.textContent = `${d >= 0 ? "+" : ""}${d} ug/m3 vs today`;
    lstmDeltaEl.style.color = d > 0 ? "#f87171" : "#34d399";
  }

  // Consensus Card
  const ensembleEl = document.getElementById("kpiEnsemblePm25");
  const ensembleDiffEl = document.getElementById("kpiEnsembleDiff");
  if (ensembleEl) ensembleEl.textContent = pred.ensemble_average_pm25;
  if (ensembleDiffEl) {
    const spread = Math.abs(pred.random_forest.predicted_pm25 - pred.lstm.predicted_pm25).toFixed(2);
    ensembleDiffEl.textContent = `RF vs LSTM spread: +/- ${spread} ug/m3`;
  }

  // Health Advisory Card
  const advEl = document.getElementById("healthAdvisoryText");
  const advRiskBadge = document.getElementById("healthRiskBadge");
  if (advEl) {
    advEl.textContent = pred.random_forest.health_advisory;
  }
  if (advRiskBadge) {
    advRiskBadge.textContent = `Risk Level: ${pred.random_forest.category}`;
    advRiskBadge.style.backgroundColor = `${pred.random_forest.color}25`;
    advRiskBadge.style.color = pred.random_forest.color;
    advRiskBadge.style.border = `1px solid ${pred.random_forest.color}60`;
  }
}

// --- Render Lookback Table ---
function renderLookbackTable(history) {
  const tbody = document.getElementById("lookbackTableBody");
  if (!tbody) return;
  tbody.innerHTML = "";

  history.forEach((row, i) => {
    const tr = document.createElement("tr");
    const catColor = CPCB_COLORS[row.bucket] || "#f59e0b";
    tr.innerHTML = `
      <td><strong>T - ${6 - i}</strong> (${row.date})</td>
      <td><span style="font-weight:700; color:#0284c7">${row.pm25}</span> ug/m3</td>
      <td>${row.aqi}</td>
      <td>
        <span class="kpi-badge" style="background:${catColor}20; color:${catColor}; border:1px solid ${catColor}50">
          ${row.bucket}
        </span>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

// --- Chart 1: Historical PM2.5 Trajectory ---
function renderHistoricalChart(data) {
  const ctx = document.getElementById("historicalChart");
  if (!ctx) return;

  if (State.charts.historical) {
    State.charts.historical.destroy();
  }

  const labels = data.records.map(r => r.date);
  const pm25Values = data.records.map(r => r.pm25);
  const aqiValues = data.records.map(r => r.aqi);

  // Compute 7-day rolling average for smooth curve
  const rolling7 = [];
  for (let i = 0; i < pm25Values.length; i++) {
    const start = Math.max(0, i - 6);
    const slice = pm25Values.slice(start, i + 1);
    const avg = slice.reduce((a, b) => a + b, 0) / slice.length;
    rolling7.push(Number(avg.toFixed(2)));
  }

  State.charts.historical = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Daily PM2.5 (ug/m3)",
          data: pm25Values,
          borderColor: "#0284c7",
          backgroundColor: "rgba(14, 165, 233, 0.12)",
          borderWidth: 2,
          fill: true,
          tension: 0.1,
          pointRadius: labels.length > 100 ? 0 : 2
        },
        {
          label: "7-Day Moving Avg",
          data: rolling7,
          borderColor: "#0ea5e9",
          borderWidth: 2.5,
          fill: false,
          tension: 0.3,
          pointRadius: 0
        },
        {
          label: "Recorded AQI",
          data: aqiValues,
          borderColor: "#d97706",
          borderWidth: 1.5,
          borderDash: [4, 4],
          fill: false,
          yAxisID: "yAqi",
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#334155", font: { family: "Outfit" } }
        },
        tooltip: {
          backgroundColor: "#ffffff",
          titleColor: "#0f172a",
          bodyColor: "#334155",
          borderColor: "#38bdf8",
          borderWidth: 1.5,
          padding: 10,
          boxShadow: "0 4px 12px rgba(14, 165, 233, 0.15)"
        }
      },
      scales: {
        x: {
          grid: { color: "rgba(14, 165, 233, 0.08)" },
          ticks: { color: "#475569", maxTicksLimit: 12 }
        },
        y: {
          grid: { color: "rgba(14, 165, 233, 0.08)" },
          ticks: { color: "#475569" },
          title: { display: true, text: "PM2.5 (ug/m3)", color: "#0369a1" }
        },
        yAqi: {
          position: "right",
          grid: { drawOnChartArea: false },
          ticks: { color: "#d97706" },
          title: { display: true, text: "AQI Index", color: "#d97706" }
        }
      }
    }
  });
}

// --- Chart 2: Multi-Pollutant Distribution ---
function renderPollutantChart(data) {
  const ctx = document.getElementById("pollutantChart");
  if (!ctx) return;

  if (State.charts.pollutants) {
    State.charts.pollutants.destroy();
  }

  const labels = data.records.map(r => r.date);
  const no2 = data.records.map(r => r.no2);
  const so2 = data.records.map(r => r.so2);
  const o3 = data.records.map(r => r.o3);
  const co = data.records.map(r => r.co);

  State.charts.pollutants = new Chart(ctx, {
    type: "line",
    data: {
      labels: labels,
      datasets: [
        { label: "NO2", data: no2, borderColor: "#e11d48", borderWidth: 1.5, pointRadius: 0 },
        { label: "SO2", data: so2, borderColor: "#059669", borderWidth: 1.5, pointRadius: 0 },
        { label: "O3", data: o3, borderColor: "#6366f1", borderWidth: 1.5, pointRadius: 0 },
        { label: "CO (mg/m3)", data: co, borderColor: "#ea580c", borderWidth: 1.5, pointRadius: 0 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#334155" } }
      },
      scales: {
        x: { grid: { color: "rgba(14, 165, 233, 0.08)" }, ticks: { color: "#475569", maxTicksLimit: 10 } },
        y: { grid: { color: "rgba(14, 165, 233, 0.08)" }, ticks: { color: "#475569" } }
      }
    }
  });
}

// --- Load Multi-City Forecasts ---
async function loadMultiCityForecasts() {
  showLoading("Generating next-day forecasts across 26 Indian urban centers...");
  try {
    const res = await fetch(`${API_BASE}/api/forecasts/multi-city`);
    if (!res.ok) throw new Error("Multi-city API error");
    const data = await res.json();
    State.multiCityData = data.forecasts;

    renderMultiCityChart(State.multiCityData);
    renderMultiCityTable(State.multiCityData);
  } catch (err) {
    console.error("Multi-city load error:", err);
  } finally {
    hideLoading();
  }
}

function renderMultiCityChart(forecasts) {
  const ctx = document.getElementById("multiCityChart");
  if (!ctx) return;
  if (State.charts.multiCity) State.charts.multiCity.destroy();

  const sorted = [...forecasts].sort((a, b) => b.rf_pm25 - a.rf_pm25);
  const cityLabels = sorted.map(f => f.city);
  const currentVals = sorted.map(f => f.current_pm25);
  const rfVals = sorted.map(f => f.rf_pm25);
  const lstmVals = sorted.map(f => f.lstm_pm25);

  State.charts.multiCity = new Chart(ctx, {
    type: "bar",
    data: {
      labels: cityLabels,
      datasets: [
        { label: "Current PM2.5", data: currentVals, backgroundColor: "rgba(148, 163, 184, 0.5)", borderRadius: 4 },
        { label: "Random Forest Predicted", data: rfVals, backgroundColor: "#0284c7", borderRadius: 4 },
        { label: "LSTM Predicted", data: lstmVals, backgroundColor: "#38bdf8", borderRadius: 4 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#334155" } },
        tooltip: {
          mode: "index",
          intersect: false,
          backgroundColor: "#ffffff",
          titleColor: "#0f172a",
          bodyColor: "#334155",
          borderColor: "#38bdf8",
          borderWidth: 1.5,
          padding: 10
        }
      },
      scales: {
        x: { ticks: { color: "#475569", maxRotation: 45, minRotation: 45 }, grid: { display: false } },
        y: { ticks: { color: "#475569" }, grid: { color: "rgba(14, 165, 233, 0.08)" }, title: { display: true, text: "PM2.5 (ug/m3)", color: "#0369a1" } }
      }
    }
  });
}

function renderMultiCityTable(forecasts) {
  const tbody = document.getElementById("multiCityTableBody");
  if (!tbody) return;
  tbody.innerHTML = "";

  const sorted = [...forecasts].sort((a, b) => b.rf_pm25 - a.rf_pm25);
  sorted.forEach(item => {
    const tr = document.createElement("tr");
    const rfColor = CPCB_COLORS[item.rf_category] || "#f59e0b";
    const lstmColor = CPCB_COLORS[item.lstm_category] || "#f59e0b";

    tr.innerHTML = `
      <td><strong>${item.city}</strong></td>
      <td>${item.current_pm25} ug/m3</td>
      <td><span style="color:#0284c7; font-weight:700">${item.rf_pm25}</span> ug/m3</td>
      <td>
        <span class="kpi-badge" style="background:${rfColor}20; color:${rfColor}; border:1px solid ${rfColor}50">
          ${item.rf_category} (AQI ${item.rf_aqi})
        </span>
      </td>
      <td><span style="color:#0ea5e9; font-weight:700">${item.lstm_pm25}</span> ug/m3</td>
      <td>
        <span class="kpi-badge" style="background:${lstmColor}20; color:${lstmColor}; border:1px solid ${lstmColor}50">
          ${item.lstm_category}
        </span>
      </td>
      <td><strong>${item.ensemble_pm25}</strong></td>
      <td>
        <button class="btn btn-secondary" style="padding:4px 8px; font-size:11px" onclick="selectAndSwitchCity('${item.city}')">
          View Profile
        </button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

window.selectAndSwitchCity = function(cityName) {
  document.querySelector(".nav-item[data-tab='overview']").click();
  switchCity(cityName);
};

// --- Load Model Benchmark Metrics & Feature Importance ---
async function loadModelMetrics() {
  try {
    const [metricsRes, fiRes] = await Promise.all([
      fetch(`${API_BASE}/api/metrics`),
      fetch(`${API_BASE}/api/feature-importance`)
    ]);

    const metricsData = await metricsRes.json();
    const fiData = await fiRes.json();
    State.metricsData = metricsData;

    renderModelComparisonCards(metricsData);
    renderMetricsChart(metricsData);
    renderFeatureImportanceChart(fiData.features);
  } catch (err) {
    console.error("Model metrics error:", err);
  }
}

function renderModelComparisonCards(data) {
  const comp = data.fair_comparison;
  if (!comp) return;

  const rfMaeEl = document.getElementById("metricRfMae");
  const rfRmseEl = document.getElementById("metricRfRmse");
  const rfR2El = document.getElementById("metricRfR2");

  const lstmMaeEl = document.getElementById("metricLstmMae");
  const lstmRmseEl = document.getElementById("metricLstmRmse");
  const lstmR2El = document.getElementById("metricLstmR2");

  if (rfMaeEl) rfMaeEl.textContent = comp.random_forest.mae.toFixed(3);
  if (rfRmseEl) rfRmseEl.textContent = comp.random_forest.rmse.toFixed(3);
  if (rfR2El) rfR2El.textContent = (comp.random_forest.r2 * 100).toFixed(2) + "%";

  if (lstmMaeEl) lstmMaeEl.textContent = comp.lstm.mae.toFixed(3);
  if (lstmRmseEl) lstmRmseEl.textContent = comp.lstm.rmse.toFixed(3);
  if (lstmR2El) lstmR2El.textContent = (comp.lstm.r2 * 100).toFixed(2) + "%";
}

function renderMetricsChart(data) {
  const ctx = document.getElementById("metricsRadarChart");
  if (!ctx) return;
  if (State.charts.modelMetrics) State.charts.modelMetrics.destroy();

  const comp = data.fair_comparison;
  State.charts.modelMetrics = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["Mean Absolute Error (MAE)", "Root Mean Squared Error (RMSE)", "R² Score (%)"],
      datasets: [
        {
          label: "Random Forest Regressor",
          data: [comp.random_forest.mae, comp.random_forest.rmse, comp.random_forest.r2 * 100],
          backgroundColor: "#0284c7",
          borderRadius: 6
        },
        {
          label: "Stacked LSTM Network",
          data: [comp.lstm.mae, comp.lstm.rmse, comp.lstm.r2 * 100],
          backgroundColor: "#38bdf8",
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: "#334155" } }
      },
      scales: {
        x: { ticks: { color: "#475569" }, grid: { display: false } },
        y: { ticks: { color: "#475569" }, grid: { color: "rgba(14, 165, 233, 0.08)" } }
      }
    }
  });
}

function renderFeatureImportanceChart(features) {
  const ctx = document.getElementById("featureImportanceChart");
  if (!ctx) return;
  if (State.charts.featureImportance) State.charts.featureImportance.destroy();

  const top12 = features.slice(0, 12);
  const labels = top12.map(f => f.feature);
  const values = top12.map(f => f.importance);

  State.charts.featureImportance = new Chart(ctx, {
    type: "bar",
    data: {
      labels: labels,
      datasets: [
        {
          label: "Importance Contribution (%)",
          data: values,
          backgroundColor: values.map((v, i) => i === 0 ? "#0284c7" : "#38bdf8"),
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false }
      },
      scales: {
        x: { ticks: { color: "#475569" }, grid: { color: "rgba(14, 165, 233, 0.08)" }, title: { display: true, text: "Relative Feature Weight (%)", color: "#0369a1" } },
        y: { ticks: { color: "#0f172a" }, grid: { display: false } }
      }
    }
  });
}

// --- What-If Simulator Studio ---
function populateSimulatorDefaults(pred) {
  if (!pred || !pred.lookback_history || !pred.lookback_history.length) return;
  const last = pred.current_observation;
  const pm25Input = document.getElementById("simPm25");
  if (pm25Input) pm25Input.value = last.pm25;
}

async function runCustomSimulation() {
  const pm25 = parseFloat(document.getElementById("simPm25").value) || 50;
  const co = parseFloat(document.getElementById("simCO").value) || 1.2;
  const no2 = parseFloat(document.getElementById("simNO2").value) || 25;
  const so2 = parseFloat(document.getElementById("simSO2").value) || 12;
  const o3 = parseFloat(document.getElementById("simO3").value) || 30;
  const isDiwali = document.getElementById("simDiwali").checked ? 1 : 0;
  const isStubble = document.getElementById("simStubble").checked ? 1 : 0;

  // Approximate current city encoded value
  const cityIndex = State.cities.findIndex(c => c.city === State.currentCity) || 0;

  const scenarioPayload = {
    "PM2.5": pm25,
    "NO": 15.0,
    "NO2": no2,
    "CO": co,
    "SO2": so2,
    "O3": o3,
    "AQI": Math.round(pm25 * 1.8),
    "Month": 10,
    "Year": 2020,
    "Day": 15,
    "City_Encoded": cityIndex,
    "Season_Encoded": 3,
    "AQI_Lag1": Math.round(pm25 * 1.8),
    "AQI_Lag3": Math.round(pm25 * 1.7),
    "AQI_Lag7": Math.round(pm25 * 1.6),
    "AQI_Rolling7": Math.round(pm25 * 1.7),
    "Is_Diwali": isDiwali,
    "Is_Stubble_Season": isStubble
  };

  showLoading("Evaluating simulation scenario through dual ML models...");
  try {
    const res = await fetch(`${API_BASE}/api/predict/next-day`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        city: State.currentCity,
        custom_scenario: scenarioPayload
      })
    });
    if (!res.ok) throw new Error("Simulation API call failed");
    const data = await res.json();
    renderSimulationResult(data);
  } catch (err) {
    console.error("Simulation error:", err);
  } finally {
    hideLoading();
  }
}

function renderSimulationResult(result) {
  const resCard = document.getElementById("simulationResultCard");
  if (!resCard) return;
  resCard.style.display = "block";

  const rfVal = document.getElementById("simRfVal");
  const lstmVal = document.getElementById("simLstmVal");
  const catBadge = document.getElementById("simCategoryBadge");
  const advText = document.getElementById("simAdvisoryText");

  if (rfVal) rfVal.textContent = `${result.random_forest.predicted_pm25} ug/m3`;
  if (lstmVal) lstmVal.textContent = `${result.lstm.predicted_pm25} ug/m3`;
  if (catBadge) {
    catBadge.textContent = `${result.random_forest.category} (AQI ${result.random_forest.predicted_aqi})`;
    catBadge.style.backgroundColor = `${result.random_forest.color}25`;
    catBadge.style.color = result.random_forest.color;
    catBadge.style.border = `1px solid ${result.random_forest.color}60`;
  }
  if (advText) {
    advText.textContent = result.random_forest.health_advisory;
  }

  resCard.scrollIntoView({ behavior: "smooth" });
}
