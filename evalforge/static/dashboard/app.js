(() => {
  const PALETTE = ["#58a6ff", "#3fb950", "#bc8cff", "#39c5cf", "#d29922", "#f85149"];
  const rootEl = document.getElementById("view-root");
  const breadcrumbsEl = document.getElementById("breadcrumbs");
  const errorBannerEl = document.getElementById("error-banner");
  const refreshBtn = document.getElementById("refresh-btn");

  const state = {
    projectFilter: "",
    itemStatusFilter: "all",
    itemQuery: "",
    currentRun: null,
  };

  function esc(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatValue(value) {
    if (value === null || value === undefined) return "—";
    if (typeof value === "string") return value;
    return JSON.stringify(value, null, 2);
  }

  function fmtNum(value, digits = 3) {
    if (value === null || value === undefined || Number.isNaN(Number(value))) return "—";
    return Number(value).toFixed(digits);
  }

  function fmtCost(value) {
    if (value === null || value === undefined) return "—";
    return `$${Number(value).toFixed(4)}`;
  }

  function fmtPct(value) {
    if (value === null || value === undefined) return "—";
    return `${(Number(value) * 100).toFixed(1)}%`;
  }

  function fmtDate(iso) {
    if (!iso) return "—";
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function statusBadge(status) {
    const cls =
      status === "completed"
        ? "badge-completed"
        : status === "failed"
          ? "badge-failed"
          : "badge-pending";
    return `<span class="badge ${cls}">${esc(status || "none")}</span>`;
  }

  function showError(msg) {
    if (!msg) {
      errorBannerEl.classList.add("hidden");
      errorBannerEl.textContent = "";
      return;
    }
    errorBannerEl.classList.remove("hidden");
    errorBannerEl.textContent = msg;
  }

  async function apiGet(url) {
    const resp = await fetch(url, { headers: { Accept: "application/json" } });
    if (!resp.ok) {
      throw new Error(`Request failed (${resp.status}): ${await resp.text()}`);
    }
    return resp.json();
  }

  function setBreadcrumbs(items) {
    breadcrumbsEl.innerHTML = items
      .map((item, idx) => {
        const sep = idx > 0 ? `<span>/</span>` : "";
        if (item.href) return `${sep}<a href="${esc(item.href)}">${esc(item.label)}</a>`;
        return `${sep}<span>${esc(item.label)}</span>`;
      })
      .join("");
  }

  function renderScoreTrendSvg(points, metricNames) {
    if (!points.length || !metricNames.length) {
      return `<div class="empty-state">No scored metrics yet.</div>`;
    }
    const w = 720;
    const h = 230;
    const pad = { top: 18, right: 20, bottom: 40, left: 46 };
    const innerW = w - pad.left - pad.right;
    const innerH = h - pad.top - pad.bottom;

    const xAt = (idx) =>
      points.length === 1 ? pad.left + innerW / 2 : pad.left + (idx / (points.length - 1)) * innerW;
    const yAt = (val) => pad.top + (1 - Math.max(0, Math.min(1, val))) * innerH;

    const grid = [0, 0.25, 0.5, 0.75, 1]
      .map((tick) => {
        const y = yAt(tick);
        return `
          <line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="#2c3440" stroke-dasharray="3 3" />
          <text x="${pad.left - 8}" y="${y + 4}" fill="#8b949e" font-size="11" text-anchor="end">${tick.toFixed(2)}</text>
        `;
      })
      .join("");

    const xLabels = points
      .map((p, idx) => {
        const x = xAt(idx);
        return `<text x="${x}" y="${h - 14}" fill="#8b949e" font-size="11" text-anchor="middle">${esc(p.label)}</text>`;
      })
      .join("");

    const series = metricNames
      .map((metric, sIdx) => {
        const color = PALETTE[sIdx % PALETTE.length];
        const coords = points
          .map((p, idx) =>
            metric in p.metrics ? { x: xAt(idx), y: yAt(p.metrics[metric]), v: p.metrics[metric], label: p.label, runId: p.run_id } : null
          )
          .filter(Boolean);
        if (!coords.length) return "";
        const line =
          coords.length > 1
            ? `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${coords.map((c) => `${c.x},${c.y}`).join(" ")}" />`
            : "";
        const dots = coords
          .map(
            (c) => `
              <circle cx="${c.x}" cy="${c.y}" r="4.5" fill="${color}" stroke="#0d1117" stroke-width="1.5" style="cursor:pointer" data-run-id="${esc(c.runId)}">
                <title>${esc(metric)} · ${esc(c.label)}: ${c.v.toFixed(4)}</title>
              </circle>`
          )
          .join("");
        return `${line}${dots}`;
      })
      .join("");

    const legend = metricNames
      .map(
        (m, idx) =>
          `<span class="legend-item"><span class="legend-swatch" style="background:${PALETTE[idx % PALETTE.length]}"></span>${esc(m)}</span>`
      )
      .join("");

    return `
      <div class="legend" style="margin-bottom:8px">${legend}</div>
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Score trend over time">
        ${grid}
        ${xLabels}
        ${series}
      </svg>
    `;
  }

  function renderCostBarSvg(points) {
    if (!points.length) return `<div class="empty-state">No runs yet.</div>`;
    const w = 520;
    const h = 230;
    const pad = { top: 22, right: 16, bottom: 40, left: 58 };
    const innerW = w - pad.left - pad.right;
    const innerH = h - pad.top - pad.bottom;

    const values = points.map((p) => Number(p.total_cost || 0));
    const maxVal = Math.max(...values, 0.0001) * 1.15;
    const slotW = innerW / points.length;
    const barW = Math.min(48, Math.max(12, slotW * 0.55));

    const grid = [0, 0.5, 1]
      .map((frac) => {
        const y = pad.top + (1 - frac) * innerH;
        const val = maxVal * frac;
        return `
          <line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="#2c3440" stroke-dasharray="3 3" />
          <text x="${pad.left - 8}" y="${y + 4}" fill="#8b949e" font-size="11" text-anchor="end">$${val.toFixed(4)}</text>
        `;
      })
      .join("");

    const bars = points
      .map((p, idx) => {
        const val = Number(p.total_cost || 0);
        const bh = Math.max(2, (val / maxVal) * innerH);
        const x = pad.left + idx * slotW + (slotW - barW) / 2;
        const y = pad.top + innerH - bh;
        const cx = x + barW / 2;
        return `
          <rect x="${x}" y="${y}" width="${barW}" height="${bh}" rx="3" fill="#39c5cf" style="cursor:pointer" data-run-id="${esc(p.run_id)}">
            <title>${esc(p.label)}: ${fmtCost(val)} · cache hit ${fmtPct(p.cache_hit_rate)}</title>
          </rect>
          <text x="${cx}" y="${Math.max(12, y - 5)}" fill="#e6edf3" font-size="10" text-anchor="middle">${fmtCost(val)}</text>
          <text x="${cx}" y="${h - 14}" fill="#8b949e" font-size="11" text-anchor="middle">${esc(p.label)}</text>
        `;
      })
      .join("");

    return `
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Total cost per run">
        ${grid}
        ${bars}
      </svg>
    `;
  }

  function renderLatencyBarSvg(points) {
    if (!points.length) return `<div class="empty-state">No runs yet.</div>`;
    const w = 520;
    const h = 230;
    const pad = { top: 22, right: 16, bottom: 40, left: 52 };
    const innerW = w - pad.left - pad.right;
    const innerH = h - pad.top - pad.bottom;

    const maxVal =
      Math.max(...points.flatMap((p) => [Number(p.p50_latency_ms || 0), Number(p.p95_latency_ms || 0)]), 1) * 1.15;
    const slotW = innerW / points.length;
    const groupW = Math.min(54, Math.max(16, slotW * 0.65));
    const barW = (groupW - 4) / 2;

    const grid = [0, 0.5, 1]
      .map((frac) => {
        const y = pad.top + (1 - frac) * innerH;
        const val = maxVal * frac;
        return `
          <line x1="${pad.left}" y1="${y}" x2="${w - pad.right}" y2="${y}" stroke="#2c3440" stroke-dasharray="3 3" />
          <text x="${pad.left - 8}" y="${y + 4}" fill="#8b949e" font-size="11" text-anchor="end">${val.toFixed(0)}ms</text>
        `;
      })
      .join("");

    const bars = points
      .map((p, idx) => {
        const p50 = Number(p.p50_latency_ms || 0);
        const p95 = Number(p.p95_latency_ms || 0);
        const h50 = Math.max(2, (p50 / maxVal) * innerH);
        const h95 = Math.max(2, (p95 / maxVal) * innerH);
        const gx = pad.left + idx * slotW + (slotW - groupW) / 2;
        const cx = gx + groupW / 2;
        return `
          <rect x="${gx}" y="${pad.top + innerH - h50}" width="${barW}" height="${h50}" rx="2" fill="#58a6ff" style="cursor:pointer" data-run-id="${esc(p.run_id)}">
            <title>${esc(p.label)} p50: ${fmtNum(p50, 1)} ms</title>
          </rect>
          <rect x="${gx + barW + 4}" y="${pad.top + innerH - h95}" width="${barW}" height="${h95}" rx="2" fill="#d29922" style="cursor:pointer" data-run-id="${esc(p.run_id)}">
            <title>${esc(p.label)} p95: ${fmtNum(p95, 1)} ms</title>
          </rect>
          <text x="${cx}" y="${h - 14}" fill="#8b949e" font-size="11" text-anchor="middle">${esc(p.label)}</text>
        `;
      })
      .join("");

    return `
      <div class="legend" style="margin-bottom:8px">
        <span class="legend-item"><span class="legend-swatch" style="background:#58a6ff"></span>p50 latency</span>
        <span class="legend-item"><span class="legend-swatch" style="background:#d29922"></span>p95 latency</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${w} ${h}" role="img" aria-label="Latency p50 and p95 per run">
        ${grid}
        ${bars}
      </svg>
    `;
  }

  function bindRunClicks() {
    rootEl.querySelectorAll("[data-run-id]").forEach((el) => {
      el.addEventListener("click", () => {
        window.location.hash = `#runs/${el.getAttribute("data-run-id")}`;
      });
    });
  }

  async function renderExperimentsView() {
    setBreadcrumbs([{ label: "Experiments" }]);
    const [projectsResp, experiments] = await Promise.all([
      apiGet("/api/v1/projects?limit=200"),
      apiGet(
        state.projectFilter
          ? `/api/v1/dashboard/experiments?project_id=${encodeURIComponent(state.projectFilter)}`
          : "/api/v1/dashboard/experiments"
      ),
    ]);

    const totalRuns = experiments.reduce((sum, e) => sum + e.run_count, 0);
    const projectOpts = (projectsResp.items || [])
      .map(
        (p) =>
          `<option value="${esc(p.id)}" ${state.projectFilter === p.id ? "selected" : ""}>${esc(p.name)}</option>`
      )
      .join("");

    const rowsHtml = experiments.length
      ? experiments
          .map((e) => {
            const metricPills = Object.entries(e.latest_metrics || {})
              .map(([k, v]) => `<span class="badge badge-neutral">${esc(k)}: ${fmtNum(v, 3)}</span>`)
              .join("");
            return `
              <tr class="clickable" data-exp-id="${esc(e.id)}">
                <td><strong>${esc(e.name)}</strong><div class="page-subtitle mono">${esc(e.model)}</div></td>
                <td>${esc(e.project_name)}</td>
                <td>${esc(e.dataset_name)}</td>
                <td class="num">${e.run_count}</td>
                <td>${e.latest_run_status ? statusBadge(e.latest_run_status) : `<span class="page-subtitle">No runs</span>`}</td>
                <td><div class="metric-pills">${metricPills || "—"}</div></td>
                <td class="num">${e.latest_p95_latency_ms !== null ? `${fmtNum(e.latest_p95_latency_ms, 0)} ms` : "—"}</td>
                <td class="num">${e.latest_total_cost !== null ? fmtCost(e.latest_total_cost) : "—"}</td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="8"><div class="empty-state">No experiments found. Run <span class="mono">evalforge seed</span> to load the demo support-bot dataset.</div></td></tr>`;

    rootEl.innerHTML = `
      <div class="page-header">
        <div>
          <h1 class="page-title">Experiments</h1>
          <p class="page-subtitle">Track prompt evaluations, score trends, latency, and cost across runs.</p>
        </div>
        <div class="filter-bar">
          <select id="project-filter" aria-label="Filter by project">
            <option value="">All projects</option>
            ${projectOpts}
          </select>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Experiments</div><div class="kpi-value">${experiments.length}</div></div>
        <div class="kpi-card"><div class="kpi-label">Total Runs</div><div class="kpi-value">${totalRuns}</div></div>
        <div class="kpi-card"><div class="kpi-label">Projects</div><div class="kpi-value">${(projectsResp.items || []).length}</div></div>
      </div>

      <div class="panel">
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Project</th>
                <th>Dataset</th>
                <th class="num">Runs</th>
                <th>Latest Status</th>
                <th>Latest Metrics</th>
                <th class="num">p95 Latency</th>
                <th class="num">Total Cost</th>
              </tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
      </div>
    `;

    const filterEl = document.getElementById("project-filter");
    if (filterEl) {
      filterEl.addEventListener("change", () => {
        state.projectFilter = filterEl.value;
        renderExperimentsView().catch((err) => showError(err.message));
      });
    }
    rootEl.querySelectorAll("[data-exp-id]").forEach((row) => {
      row.addEventListener("click", () => {
        window.location.hash = `#experiments/${row.getAttribute("data-exp-id")}`;
      });
    });
  }

  async function renderExperimentDetailView(experimentId) {
    const data = await apiGet(`/api/v1/dashboard/experiments/${encodeURIComponent(experimentId)}/trends`);
    setBreadcrumbs([
      { label: "Experiments", href: "#experiments" },
      { label: data.experiment_name },
    ]);

    const runsRows = data.points
      .slice()
      .reverse()
      .map((p) => {
        const pills = Object.entries(p.metrics || {})
          .map(([k, v]) => `<span class="badge badge-neutral">${esc(k)}: ${fmtNum(v, 3)}</span>`)
          .join("");
        return `
          <tr class="clickable" data-run-id="${esc(p.run_id)}">
            <td><strong>${esc(p.label)}</strong><div class="page-subtitle mono">${esc(p.run_id.slice(0, 8))}</div></td>
            <td>${statusBadge(p.status)}</td>
            <td class="mono">${esc(p.model || "—")}</td>
            <td class="num">${p.completed_items}/${p.total_items}</td>
            <td><div class="metric-pills">${pills || "—"}</div></td>
            <td class="num">${fmtPct(p.cache_hit_rate)}</td>
            <td class="num">${p.p50_latency_ms !== null ? `${fmtNum(p.p50_latency_ms, 0)} ms` : "—"}</td>
            <td class="num">${p.p95_latency_ms !== null ? `${fmtNum(p.p95_latency_ms, 0)} ms` : "—"}</td>
            <td class="num">${fmtCost(p.total_cost)}</td>
            <td>${esc(fmtDate(p.created_at))}</td>
          </tr>
        `;
      })
      .join("");

    rootEl.innerHTML = `
      <div class="page-header">
        <div>
          <h1 class="page-title">${esc(data.experiment_name)}</h1>
          <p class="page-subtitle">${esc(data.project_name)} · Dataset: ${esc(data.dataset_name)} · Model: <span class="mono">${esc(data.model)}</span></p>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Score Trend Over Time</h2></div>
        ${renderScoreTrendSvg(data.points, data.metric_names)}
      </div>

      <div class="charts-grid">
        <div class="panel">
          <div class="panel-header"><h2 class="panel-title">Total Cost per Run</h2></div>
          ${renderCostBarSvg(data.points)}
        </div>
        <div class="panel">
          <div class="panel-header"><h2 class="panel-title">Latency p50 / p95 per Run</h2></div>
          ${renderLatencyBarSvg(data.points)}
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Runs</h2></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>Model</th>
                <th class="num">Items</th>
                <th>Metrics</th>
                <th class="num">Cache Hit</th>
                <th class="num">p50</th>
                <th class="num">p95</th>
                <th class="num">Cost</th>
                <th>Created</th>
              </tr>
            </thead>
            <tbody>${runsRows || `<tr><td colspan="10"><div class="empty-state">No runs yet.</div></td></tr>`}</tbody>
          </table>
        </div>
      </div>

      <div class="panel">
        <div class="panel-header"><h2 class="panel-title">Prompt Template</h2></div>
        <pre class="code-block">${esc(data.prompt_template)}</pre>
      </div>
    `;
    bindRunClicks();
  }

  function renderDrilldownItems(items) {
    const query = state.itemQuery.trim().toLowerCase();
    const filtered = items.filter((item) => {
      if (state.itemStatusFilter !== "all" && item.status !== state.itemStatusFilter) {
        return false;
      }
      if (!query) return true;
      const haystack = JSON.stringify({
        input: item.input,
        expected: item.expected_output,
        output: item.output,
        scores: item.scores,
      }).toLowerCase();
      return haystack.includes(query);
    });

    if (!filtered.length) {
      return `<div class="empty-state">No items match the current filter.</div>`;
    }

    return filtered
      .map((item) => {
        const summaryText =
          item.input && typeof item.input === "object" && item.input.question
            ? item.input.question
            : formatValue(item.input);
        const scorePills = Object.entries(item.scores || {})
          .map(([k, v]) => {
            const val = v && typeof v === "object" ? v.score : v;
            const passed = v && typeof v === "object" ? v.passed : null;
            const cls = passed === false ? "badge-fail" : passed === true ? "badge-pass" : "badge-neutral";
            return `<span class="badge ${cls}">${esc(k)}: ${fmtNum(val, 2)}</span>`;
          })
          .join("");
        const scoreRows = Object.entries(item.scores || {})
          .map(([k, v]) => {
            const val = v && typeof v === "object" ? v.score : v;
            const reason = v && typeof v === "object" ? v.reason || "—" : "—";
            const passed = v && typeof v === "object" ? v.passed : null;
            return `
              <tr>
                <td><strong>${esc(k)}</strong></td>
                <td class="num">${fmtNum(val, 3)}</td>
                <td>${passed === null || passed === undefined ? "—" : passed ? `<span class="badge badge-pass">pass</span>` : `<span class="badge badge-fail">fail</span>`}</td>
                <td>${esc(reason)}</td>
              </tr>
            `;
          })
          .join("");

        return `
          <details class="drill-item">
            <summary>
              <div class="drill-question">${esc(String(summaryText).slice(0, 140))}</div>
              <div class="drill-meta">
                ${statusBadge(item.status)}
                ${scorePills}
                <span>${item.latency_ms !== null ? `${fmtNum(item.latency_ms, 0)} ms` : "—"}</span>
                <span>${item.cost !== null ? fmtCost(item.cost) : "—"}</span>
                ${item.cache_hit ? `<span class="badge badge-pass">cache hit</span>` : ""}
              </div>
            </summary>
            <div class="drill-body">
              <div class="io-grid">
                <div>
                  <div class="field-label">Input</div>
                  <pre class="code-block">${esc(formatValue(item.input))}</pre>
                </div>
                <div>
                  <div class="field-label">Expected Output</div>
                  <pre class="code-block">${esc(formatValue(item.expected_output))}</pre>
                </div>
                <div>
                  <div class="field-label">Model Output</div>
                  <pre class="code-block">${esc(formatValue(item.output))}</pre>
                </div>
              </div>
              ${item.error ? `<div class="error-banner">${esc(item.error)}</div>` : ""}
              <div class="table-wrap">
                <table>
                  <thead>
                    <tr><th>Metric</th><th class="num">Score</th><th>Pass</th><th>Reason</th></tr>
                  </thead>
                  <tbody>${scoreRows || `<tr><td colspan="4" class="page-subtitle">No scores recorded.</td></tr>`}</tbody>
                </table>
              </div>
            </div>
          </details>
        `;
      })
      .join("");
  }

  function renderRunDetailFromState() {
    const data = state.currentRun;
    if (!data) return;

    const metricCards = Object.entries(data.metrics || {})
      .map(
        ([k, v]) =>
          `<div class="kpi-card"><div class="kpi-label">${esc(k)}</div><div class="kpi-value">${fmtNum(v, 3)}</div></div>`
      )
      .join("");

    rootEl.innerHTML = `
      <div class="page-header">
        <div>
          <h1 class="page-title">Run <span class="mono">${esc(data.run_id.slice(0, 8))}</span> ${statusBadge(data.status)}</h1>
          <p class="page-subtitle">${esc(data.project_name)} · ${esc(data.experiment_name)} · Model: <span class="mono">${esc(data.model || "—")}</span> · ${esc(fmtDate(data.created_at))}</p>
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card"><div class="kpi-label">Progress</div><div class="kpi-value">${data.completed_items}/${data.total_items} (${fmtNum(data.progress_pct, 0)}%)</div></div>
        <div class="kpi-card"><div class="kpi-label">Total Cost</div><div class="kpi-value">${fmtCost(data.total_cost)}</div></div>
        <div class="kpi-card"><div class="kpi-label">p50 / p95 Latency</div><div class="kpi-value">${data.p50_latency_ms !== null ? `${fmtNum(data.p50_latency_ms, 0)} / ${fmtNum(data.p95_latency_ms, 0)} ms` : "—"}</div></div>
        <div class="kpi-card"><div class="kpi-label">Cache Hit Rate</div><div class="kpi-value">${fmtPct(data.cache_hit_rate)}</div></div>
        <div class="kpi-card"><div class="kpi-label">Tokens</div><div class="kpi-value">${data.total_tokens}</div></div>
        ${metricCards}
      </div>

      <div class="panel">
        <div class="panel-header">
          <h2 class="panel-title">Per-Item Drill-Down</h2>
          <div class="filter-bar">
            <button class="btn ${state.itemStatusFilter === "all" ? "active" : ""}" data-status-filter="all" type="button">All (${data.items.length})</button>
            <button class="btn ${state.itemStatusFilter === "completed" ? "active" : ""}" data-status-filter="completed" type="button">Completed (${data.completed_items})</button>
            <button class="btn ${state.itemStatusFilter === "failed" ? "active" : ""}" data-status-filter="failed" type="button">Failed (${data.failed_items})</button>
            <input type="search" id="item-search" placeholder="Search input, output, or reason..." value="${esc(state.itemQuery)}">
          </div>
        </div>
        <div id="drilldown-list">${renderDrilldownItems(data.items)}</div>
      </div>
    `;

    rootEl.querySelectorAll("[data-status-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.itemStatusFilter = btn.getAttribute("data-status-filter");
        renderRunDetailFromState();
      });
    });
    const searchEl = document.getElementById("item-search");
    if (searchEl) {
      searchEl.addEventListener("input", () => {
        state.itemQuery = searchEl.value;
        document.getElementById("drilldown-list").innerHTML = renderDrilldownItems(data.items);
      });
    }
  }

  async function renderRunDetailView(runId) {
    const data = await apiGet(`/api/v1/dashboard/runs/${encodeURIComponent(runId)}`);
    state.currentRun = data;
    setBreadcrumbs([
      { label: "Experiments", href: "#experiments" },
      { label: data.experiment_name, href: `#experiments/${data.experiment_id}` },
      { label: `Run ${data.run_id.slice(0, 8)}` },
    ]);
    renderRunDetailFromState();
  }

  async function route() {
    showError("");
    const hash = window.location.hash || "#experiments";
    try {
      if (hash.startsWith("#runs/")) {
        await renderRunDetailView(hash.slice("#runs/".length));
      } else if (hash.startsWith("#experiments/")) {
        await renderExperimentDetailView(hash.slice("#experiments/".length));
      } else {
        await renderExperimentsView();
      }
    } catch (err) {
      showError(err instanceof Error ? err.message : String(err));
    }
  }

  window.addEventListener("hashchange", route);
  refreshBtn.addEventListener("click", route);
  route();
})();
