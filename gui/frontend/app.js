const ACTIVITY_ICONS = {
  "Lesson": "📖",
  "Easy practice": "✏️",
  "Hard practice": "🔥",
  "Revision": "🔄",
};

const state = {
  metadata: null,
  episode: null,
  currentStepIdx: 0,
  playing: false,
  timerId: null,
  speedMs: 650,
  charts: {
    mastery: null,
    reward: null,
    qhead: null,
    cmpTraj: null,
    cmpTopic: null,
  },
  tourIdx: 0,
};

const TOUR_STEPS = [
  "1/4: Welcome! Choose an RL agent (Double DQN, MaskablePPO, or baselines) and a student profile on the left of Live Tutor.",
  "2/4: Watch the 20-topic Skill Map update in real time — locked prerequisites stay greyed out with a lock icon.",
  "3/4: Click any step in the timeline or 'Why this choice?' to inspect Q-head decomposition, SHAP, and Counterfactuals.",
  "4/4: Use Compare to race policies on the same student seed, or Results to inspect the saved 200-student benchmarks.",
];

function $(id) { return document.getElementById(id); }

function showPage(pageId) {
  document.querySelectorAll(".page").forEach((el) => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.page === pageId);
  });
  const target = $(`page-${pageId}`);
  if (target) target.classList.add("active");
  if (pageId === "explain") renderExplainPage();
  if (pageId === "results") loadResultsPage();
}

function masteryColor(val, locked) {
  if (locked) return "#475569";
  if (val >= 0.75) return "#22c55e";
  if (val >= 0.4) return "#f97316";
  return "#ef4444";
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function populateSetup() {
  const meta = state.metadata;
  const agentSel = $("setup-agent");
  agentSel.innerHTML = meta.agents.map((a) => `<option value="${a.id}">${a.label}</option>`).join("");

  const profSel = $("setup-profile");
  const cmpProf = $("cmp-profile");
  const profOpts = meta.profiles.map((p) => `<option value="${p}" ${p === "average" ? "selected" : ""}>${p}</option>`).join("");
  profSel.innerHTML = profOpts;
  cmpProf.innerHTML = profOpts;

  function syncCheckpoints() {
    const selected = meta.agents.find((a) => a.id === agentSel.value);
    const group = $("setup-ckpt-group");
    const ckptSel = $("setup-checkpoint");
    if (!selected || !selected.needs_checkpoint) {
      group.classList.add("hidden");
      ckptSel.innerHTML = "";
      return;
    }
    group.classList.remove("hidden");
    ckptSel.innerHTML = selected.checkpoints.map((c) => (
      `<option value="${c}" ${c === selected.default_checkpoint ? "selected" : ""}>${c}</option>`
    )).join("");
  }
  agentSel.addEventListener("change", syncCheckpoints);
  syncCheckpoints();
}

function renderSkillMap(stepObj) {
  const svg = $("skill-map-svg");
  const { nodes, edges } = state.metadata;
  const mastery = stepObj ? stepObj.estimated_mastery : new Array(nodes.length).fill(0.1);
  const mask = stepObj ? stepObj.action_mask : null;
  const chosenTopic = stepObj ? stepObj.topic_id : -1;

  const nodeMap = new Map(nodes.map((n) => [n.id, n]));
  const edgeSvg = edges.map((e) => {
    const s = nodeMap.get(e.source);
    const t = nodeMap.get(e.target);
    return `<line class="dag-edge" x1="${s.x + 58}" y1="${s.y}" x2="${t.x - 58}" y2="${t.y}" />`;
  }).join("");

  const nodeSvg = nodes.map((n) => {
    const m = mastery[n.id] ?? 0;
    const isUnlocked = mask ? [0, 1, 2, 3].some((k) => mask[n.id * 4 + k]) : true;
    const locked = !isUnlocked;
    const fill = masteryColor(m, locked);
    const isChosen = n.id === chosenTopic;
    const label = n.short_name.length > 16 ? n.short_name.slice(0, 15) + "…" : n.short_name;
    const badge = locked ? "🔒 " : "";
    return `
      <g class="dag-node ${isChosen ? "chosen" : ""}" transform="translate(${n.x - 58}, ${n.y - 22})">
        <title>${n.name} — Mastery: ${(m * 100).toFixed(0)}%${locked ? " (Locked)" : ""}</title>
        <rect width="116" height="44" fill="${fill}" fill-opacity="0.88" stroke="#0a1128"></rect>
        <text x="58" y="18" text-anchor="middle">${badge}${label}</text>
        <text x="58" y="34" text-anchor="middle">${(m * 100).toFixed(0)}%</text>
      </g>
    `;
  }).join("");

  svg.innerHTML = edgeSvg + nodeSvg;
}

function renderCharts() {
  if (!state.episode || typeof Chart === "undefined") return;
  const steps = state.episode.steps.slice(0, state.currentStepIdx + 1);
  const labels = steps.map((s) => `S${s.step}`);
  const avgData = steps.map((s) => +(s.avg_mastery * 100).toFixed(1));
  const rewData = steps.map((s) => s.cumulative_reward);

  const curStep = steps[steps.length - 1];
  const topicData = curStep
    ? steps.map((s) => +((s.estimated_mastery[curStep.topic_id] || 0) * 100).toFixed(1))
    : [];

  if (state.charts.mastery) state.charts.mastery.destroy();
  state.charts.mastery = new Chart($("mastery-chart"), {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Avg Mastery (%)", data: avgData, borderColor: "#22d3ee", tension: 0.25 },
        ...(curStep ? [{ label: `${curStep.topic_name} (%)`, data: topicData, borderColor: "#f97316", borderDash: [4, 4], tension: 0.25 }] : []),
      ],
    },
    options: { responsive: true, maintainAspectRatio: false, animation: false, scales: { y: { min: 0, max: 100 } } },
  });

  if (state.charts.reward) state.charts.reward.destroy();
  state.charts.reward = new Chart($("reward-chart"), {
    type: "line",
    data: {
      labels,
      datasets: [{ label: "Cumulative Reward", data: rewData, borderColor: "#4f8cff", tension: 0.25 }],
    },
    options: { responsive: true, maintainAspectRatio: false, animation: false },
  });
}

function renderDecision(stepObj) {
  const body = $("decision-body");
  if (!stepObj) {
    body.innerHTML = `<div class="empty-state">Run an episode to inspect decisions.</div>`;
    $("open-explain-btn").disabled = true;
    return;
  }
  $("open-explain-btn").disabled = false;
  const icon = ACTIVITY_ICONS[stepObj.activity_name] || "📘";
  const ansText = stepObj.correct === null ? "Simulated" : (stepObj.correct ? "✅ Correct" : "❌ Incorrect");
  const alertHtml = stepObj.forced_revision
    ? `<div class="alert alert-warn" role="status">🛡️ <strong>Progress Monitor Override:</strong> Forced revision triggered to prevent stalling/forgetting.</div>`
    : "";

  body.innerHTML = `
    <div class="decision-grid">
      <div class="stat-tile"><small>Chosen Topic</small><strong>${stepObj.topic_name}</strong></div>
      <div class="stat-tile"><small>Activity</small><strong>${icon} ${stepObj.activity_name}</strong></div>
      <div class="stat-tile"><small>Student Response</small><strong>${ansText}</strong></div>
      <div class="stat-tile"><small>Step / Total Reward</small><strong>${stepObj.reward.toFixed(2)} / ${stepObj.cumulative_reward.toFixed(2)}</strong></div>
    </div>
    <p class="muted" style="margin-top:10px;">${stepObj.text}</p>
    ${alertHtml}
  `;
}

function renderTimeline() {
  const strip = $("timeline-strip");
  if (!state.episode) {
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = state.episode.steps.map((s, idx) => `
    <button class="step-chip ${idx === state.currentStepIdx ? "active" : ""} ${s.forced_revision ? "forced" : ""}"
            data-idx="${idx}" title="Step ${s.step}: ${s.action_description}">
      <strong>S${s.step}</strong><br />
      <span>${ACTIVITY_ICONS[s.activity_name] || "📘"} ${(s.avg_mastery * 100).toFixed(0)}%</span>
    </button>
  `).join("");
  strip.querySelectorAll(".step-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      pausePlayback();
      state.currentStepIdx = Number(btn.dataset.idx);
      syncTutorView();
    });
  });
}

function syncTutorView() {
  const ep = state.episode;
  const stepObj = ep ? ep.steps[state.currentStepIdx] : null;
  $("step-counter").textContent = ep ? `Step ${state.currentStepIdx + 1} / ${ep.steps.length}` : "Step 0 / 0";
  renderSkillMap(stepObj);
  renderDecision(stepObj);
  renderCharts();
  renderTimeline();
}

function pausePlayback() {
  state.playing = false;
  if (state.timerId) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
  $("btn-play").textContent = "▶ Play";
}

function togglePlay() {
  if (!state.episode) return;
  if (state.playing) {
    pausePlayback();
    return;
  }
  if (state.currentStepIdx >= state.episode.steps.length - 1) {
    state.currentStepIdx = 0;
  }
  state.playing = true;
  $("btn-play").textContent = "⏸ Pause";
  state.timerId = setInterval(() => {
    if (!state.episode || state.currentStepIdx >= state.episode.steps.length - 1) {
      pausePlayback();
      return;
    }
    state.currentStepIdx += 1;
    syncTutorView();
  }, state.speedMs);
}

async function runEpisode() {
  pausePlayback();
  const errBox = $("tutor-error");
  errBox.classList.add("hidden");
  const btn = $("run-episode-btn");
  btn.disabled = true;
  btn.textContent = "Running…";

  try {
    const payload = {
      agent_type: $("setup-agent").value,
      checkpoint: $("setup-checkpoint").value || null,
      profile: $("setup-profile").value,
      seed: Number($("setup-seed").value || 11),
      horizon: Number($("setup-horizon").value || 30),
      use_monitor: $("setup-monitor").checked,
    };
    state.episode = await apiJson("/api/episode", { method: "POST", body: JSON.stringify(payload) });
    state.currentStepIdx = 0;
    syncTutorView();
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Episode";
  }
}

function renderExplainPage() {
  const ep = state.episode;
  const sel = $("explain-step-select");
  if (!ep) {
    sel.innerHTML = "";
    $("explain-summary-box").textContent = "No episode loaded yet. Run an episode in Live Tutor first.";
    $("run-shap-btn").disabled = true;
    $("run-cf-btn").disabled = true;
    return;
  }
  sel.innerHTML = ep.steps.map((s, idx) => `<option value="${idx}" ${idx === state.currentStepIdx ? "selected" : ""}>Step ${s.step}: ${s.action_description}</option>`).join("");
  const stepObj = ep.steps[state.currentStepIdx];
  $("explain-subtitle").textContent = `${ep.agent_type.toUpperCase()} · Profile: ${ep.profile} · Step ${stepObj.step}`;
  $("explain-summary-box").innerHTML = `<strong>Explanation Agent:</strong> ${stepObj.text}`;

  const isDqn = ep.agent_type.toLowerCase() === "dqn";
  $("run-shap-btn").disabled = !isDqn;
  $("run-cf-btn").disabled = !isDqn;
  $("shap-container").innerHTML = isDqn
    ? `<div class="empty-state">Click <strong>Compute SHAP</strong> to analyze step ${stepObj.step}.</div>`
    : `<div class="empty-state">SHAP is available for Double DQN checkpoints.</div>`;
  $("cf-container").innerHTML = isDqn
    ? `<div class="empty-state">Click <strong>Find Counterfactual</strong> to search.</div>`
    : `<div class="empty-state">Counterfactual search is available for Double DQN checkpoints.</div>`;

  // Q-head decomposition chart
  if (state.charts.qhead) state.charts.qhead.destroy();
  if (stepObj.q_head_explanation && typeof Chart !== "undefined") {
    const heads = stepObj.q_head_explanation.head_contributions;
    const names = Object.keys(heads);
    const vals = names.map((k) => heads[k].q_value);
    state.charts.qhead = new Chart($("qhead-chart"), {
      type: "bar",
      data: {
        labels: names,
        datasets: [{
          label: "Q-Value Contribution",
          data: vals,
          backgroundColor: vals.map((v) => (v >= 0 ? "#22c55e" : "#ef4444")),
        }],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });
  }

  $("alternatives-list").innerHTML = stepObj.top_alternatives.length
    ? stepObj.top_alternatives.map((a) => `
        <div class="alt-item ${a.is_chosen ? "chosen" : ""}">
          <span>${a.is_chosen ? "✅ " : ""}${a.label}</span>
          <strong>Q = ${a.q_value}</strong>
        </div>
      `).join("")
    : `<div class="empty-state">Q-value alternatives are only exposed by Double DQN.</div>`;
}

async function runShap() {
  if (!state.episode) return;
  const stepNum = state.episode.steps[state.currentStepIdx].step;
  const box = $("shap-container");
  box.innerHTML = `<div class="empty-state">Calculating SHAP values…</div>`;
  try {
    const res = await apiJson("/api/explain/shap", {
      method: "POST",
      body: JSON.stringify({ episode_id: state.episode.episode_id, step: stepNum, top_k: 8 }),
    });
    box.innerHTML = res.top_features.map((f) => `
      <div class="feature-bar">
        <span>${f.feature} <small class="muted">(val: ${Number(f.observation_value).toFixed(2)})</small></span>
        <span class="${f.shap_value >= 0 ? "pos" : "neg"}">${f.shap_value >= 0 ? "+" : ""}${f.shap_value.toFixed(4)}</span>
      </div>
    `).join("");
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${err.message}</div>`;
  }
}

async function runCounterfactual() {
  if (!state.episode) return;
  const stepNum = state.episode.steps[state.currentStepIdx].step;
  const box = $("cf-container");
  box.innerHTML = `<div class="empty-state">Searching counterfactuals…</div>`;
  try {
    const res = await apiJson("/api/explain/counterfactual", {
      method: "POST",
      body: JSON.stringify({ episode_id: state.episode.episode_id, step: stepNum, top_k: 8 }),
    });
    if (res.found) {
      const ch = res.feature_change;
      box.innerHTML = `
        <div class="summary-banner">
          <strong>If <code>${ch.feature}</code> were ${Number(ch.counterfactual_value).toFixed(3)}</strong>
          (currently ${Number(ch.original_value).toFixed(3)}), the tutor would have chosen
          <strong>${res.counterfactual_action}</strong> instead of <strong>${res.original_action}</strong>.
        </div>
        <p class="muted" style="margin-top:8px;">${res.message}</p>
      `;
    } else {
      box.innerHTML = `<div class="empty-state">${res.message || "No single-feature counterfactual found."}</div>`;
    }
  } catch (err) {
    box.innerHTML = `<div class="alert alert-danger">${err.message}</div>`;
  }
}

async function runCompare() {
  const errBox = $("compare-error");
  errBox.classList.add("hidden");
  const checked = Array.from(document.querySelectorAll("#cmp-policy-checks input:checked")).map((el) => ({
    label: el.parentElement.textContent.trim(),
    agent_type: el.value,
  }));
  if (checked.length < 2 || checked.length > 4) {
    errBox.textContent = "Please select between 2 and 4 policies to compare.";
    errBox.classList.remove("hidden");
    return;
  }
  const btn = $("run-compare-btn");
  btn.disabled = true;
  btn.textContent = "Comparing…";
  try {
    const data = await apiJson("/api/compare", {
      method: "POST",
      body: JSON.stringify({
        policies: checked,
        profile: $("cmp-profile").value,
        seed: Number($("cmp-seed").value || 11),
        horizon: Number($("cmp-horizon").value || 30),
      }),
    });
    $("compare-results").classList.remove("hidden");
    $("compare-table").innerHTML = `
      <thead><tr><th>Policy</th><th>Total Reward</th><th>Learning Gain</th><th>Steps</th><th>Final Mastery</th><th>Violations</th></tr></thead>
      <tbody>
        ${data.results.map((r) => `
          <tr>
            <td><strong>${r.label}</strong></td>
            <td>${r.metrics.cumulative_reward.toFixed(2)}</td>
            <td>${(r.metrics.learning_gain * 100).toFixed(1)}%</td>
            <td>${r.metrics.total_steps}</td>
            <td>${(r.metrics.final_mastery_mean * 100).toFixed(1)}%</td>
            <td>${(r.metrics.prereq_violation_rate * 100).toFixed(1)}%</td>
          </tr>
        `).join("")}
      </tbody>
    `;

    const colors = ["#4f8cff", "#22d3ee", "#22c55e", "#f97316"];
    if (state.charts.cmpTraj) state.charts.cmpTraj.destroy();
    const maxLen = Math.max(...data.results.map((r) => r.avg_mastery_curve.length));
    state.charts.cmpTraj = new Chart($("cmp-trajectory-chart"), {
      type: "line",
      data: {
        labels: Array.from({ length: maxLen }, (_, i) => `S${i + 1}`),
        datasets: data.results.map((r, idx) => ({
          label: r.label,
          data: r.avg_mastery_curve.map((v) => +(v * 100).toFixed(1)),
          borderColor: colors[idx % colors.length],
          tension: 0.25,
        })),
      },
      options: { responsive: true, maintainAspectRatio: false },
    });

    if (state.charts.cmpTopic) state.charts.cmpTopic.destroy();
    state.charts.cmpTopic = new Chart($("cmp-topic-chart"), {
      type: "bar",
      data: {
        labels: data.topic_names.map((t) => (t.length > 14 ? t.slice(0, 13) + "…" : t)),
        datasets: data.results.map((r, idx) => ({
          label: r.label,
          data: r.final_mastery_by_topic.map((v) => +(v * 100).toFixed(1)),
          backgroundColor: colors[idx % colors.length],
        })),
      },
      options: { responsive: true, maintainAspectRatio: false },
    });
  } catch (err) {
    errBox.textContent = err.message;
    errBox.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Comparison";
  }
}

async function loadResultsPage() {
  if ($("results-kpis").dataset.loaded) return;
  try {
    const data = await apiJson("/api/results");
    const h = data.headlines;
    $("results-kpis").innerHTML = `
      <div class="stat-tile"><small>Double DQN (200 test students, 5 seeds)</small><strong>${h.dqn_vs_ppo.dqn_reward}</strong></div>
      <div class="stat-tile"><small>MaskablePPO (deterministic / Welch p)</small><strong>${h.dqn_vs_ppo.ppo_reward} (p=${h.dqn_vs_ppo.welch_p})</strong></div>
      <div class="stat-tile"><small>Heuristic vs Random-Valid</small><strong>${h.environment_validation.heuristic_return} vs ${h.environment_validation.random_valid_return}</strong></div>
      <div class="stat-tile"><small>Knowledge Tracer (MAE / Corr)</small><strong>${h.environment_validation.tracer_mae} / ${h.environment_validation.tracer_corr}</strong></div>
    `;
    $("results-reports").innerHTML = `
      <div class="report-box"><h3>Comparison Report</h3>${data.reports.comparison}</div>
      <div class="report-box"><h3>Ablation Report</h3>${data.reports.ablation}</div>
      <div class="report-box"><h3>Robustness Report</h3>${data.reports.robustness}</div>
    `;
    $("results-figures").innerHTML = data.figures.map((f) => `
      <figure class="figure-card">
        <img src="${f.url}" alt="${f.caption}" loading="lazy" />
        <figcaption class="muted">${f.caption}</figcaption>
      </figure>
    `).join("");
    $("results-kpis").dataset.loaded = "1";
  } catch (err) {
    $("results-kpis").innerHTML = `<div class="alert alert-danger">${err.message}</div>`;
  }
}

function showTour(idx) {
  state.tourIdx = idx;
  $("tour-step-badge").textContent = `Tip ${idx + 1} / ${TOUR_STEPS.length}`;
  $("tour-text").textContent = TOUR_STEPS[idx];
  $("tour-next").textContent = idx === TOUR_STEPS.length - 1 ? "Done" : "Next";
  $("tour-banner").classList.remove("hidden");
}

function initEvents() {
  document.querySelectorAll(".nav-btn, [data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => showPage(btn.dataset.page || btn.dataset.nav));
  });

  $("start-sim-btn").addEventListener("click", () => {
    showPage("tutor");
    if (!state.episode) runEpisode();
  });

  $("run-episode-btn").addEventListener("click", runEpisode);
  $("btn-play").addEventListener("click", togglePlay);
  $("btn-step").addEventListener("click", () => {
    pausePlayback();
    if (state.episode && state.currentStepIdx < state.episode.steps.length - 1) {
      state.currentStepIdx += 1;
      syncTutorView();
    }
  });
  $("btn-reset").addEventListener("click", () => {
    pausePlayback();
    if (state.episode) {
      state.currentStepIdx = 0;
      syncTutorView();
    }
  });
  $("speed-slider").addEventListener("input", (e) => {
    state.speedMs = Number(e.target.value);
    $("speed-label").textContent = `${(state.speedMs / 1000).toFixed(2)}s`;
    if (state.playing) { togglePlay(); togglePlay(); }
  });

  $("open-explain-btn").addEventListener("click", () => showPage("explain"));
  $("explain-step-select").addEventListener("change", (e) => {
    state.currentStepIdx = Number(e.target.value);
    renderExplainPage();
  });
  $("run-shap-btn").addEventListener("click", runShap);
  $("run-cf-btn").addEventListener("click", runCounterfactual);
  $("run-compare-btn").addEventListener("click", runCompare);

  $("theme-toggle").addEventListener("click", () => {
    const html = document.documentElement;
    const next = html.dataset.theme === "dark" ? "light" : "dark";
    html.dataset.theme = next;
    $("theme-toggle").textContent = next === "dark" ? "☀️" : "🌙";
  });

  $("help-btn").addEventListener("click", () => $("help-modal").classList.toggle("hidden"));
  $("help-close").addEventListener("click", () => $("help-modal").classList.add("hidden"));

  $("tour-reopen-btn").addEventListener("click", () => showTour(0));
  $("tour-next").addEventListener("click", () => {
    if (state.tourIdx < TOUR_STEPS.length - 1) showTour(state.tourIdx + 1);
    else { localStorage.setItem("rl_gui_tour_done", "1"); $("tour-banner").classList.add("hidden"); }
  });
  $("tour-dismiss").addEventListener("click", () => {
    localStorage.setItem("rl_gui_tour_done", "1");
    $("tour-banner").classList.add("hidden");
  });

  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    if (e.key === "?") { $("help-modal").classList.toggle("hidden"); return; }
    if (!$("page-tutor").classList.contains("active")) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    else if (e.key === "ArrowRight") { $("btn-step").click(); }
    else if (e.key.toLowerCase() === "r") { $("btn-reset").click(); }
  });
}

async function boot() {
  initEvents();
  state.metadata = await apiJson("/api/metadata");
  populateSetup();
  renderSkillMap(null);
  if (!localStorage.getItem("rl_gui_tour_done")) {
    showTour(0);
  }
}

boot();
