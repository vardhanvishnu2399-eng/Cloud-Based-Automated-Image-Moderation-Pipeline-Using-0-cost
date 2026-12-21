(() => {
  const RADIUS = 64;
  const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

  const statsNode = document.getElementById("dashboardStatsData");
  const refreshStatsBtn = document.getElementById("refreshStatsBtn");

  const statTotal = document.getElementById("statTotal");
  const statApproved = document.getElementById("statApproved");
  const statFlagged = document.getElementById("statFlagged");
  const statManualReview = document.getElementById("statManualReview");
  const statApprovedPct = document.getElementById("statApprovedPct");
  const statFlaggedPct = document.getElementById("statFlaggedPct");
  const statManualReviewPct = document.getElementById("statManualReviewPct");

  const chartTotalValue = document.getElementById("chartTotalValue");
  const arcApproved = document.getElementById("arcApproved");
  const arcReview = document.getElementById("arcReview");
  const arcFlagged = document.getElementById("arcFlagged");

  const legendApproved = document.getElementById("legendApproved");
  const legendReview = document.getElementById("legendReview");
  const legendFlagged = document.getElementById("legendFlagged");
  const barApproved = document.getElementById("barApproved");
  const barReview = document.getElementById("barReview");
  const barFlagged = document.getElementById("barFlagged");
  const chartEmptyNote = document.getElementById("chartEmptyNote");

  const recentEmpty = document.getElementById("recentEmpty");
  const recentTableWrap = document.getElementById("recentTableWrap");
  const recentActivityBody = document.getElementById("recentActivityBody");

  function pctText(count, total) {
    if (!total) return "0.0% of total";
    return `${((count / total) * 100).toFixed(1)}% of total`;
  }

  function pctWidth(count, total) {
    if (!total) return "0%";
    return `${((count / total) * 100).toFixed(1)}%`;
  }

  function setSegment(circleEl, length, offset) {
    if (length <= 0) {
      circleEl.style.strokeDasharray = `0 ${CIRCUMFERENCE}`;
      circleEl.style.strokeDashoffset = "0";
      circleEl.style.opacity = "0";
      return;
    }
    circleEl.style.opacity = "1";
    circleEl.style.strokeDasharray = `${length} ${CIRCUMFERENCE}`;
    circleEl.style.strokeDashoffset = `${-offset}`;
  }

  function renderStats(stats) {
    const total = Number(stats.total || 0);
    const approved = Number(stats.approved || 0);
    const manualReview = Number(stats.manual_review || 0);
    const flagged = Number(stats.flagged || 0);

    statTotal.textContent = String(total);
    statApproved.textContent = String(approved);
    statFlagged.textContent = String(flagged);
    statManualReview.textContent = String(manualReview);

    statApprovedPct.textContent = pctText(approved, total);
    statFlaggedPct.textContent = pctText(flagged, total);
    statManualReviewPct.textContent = pctText(manualReview, total);

    chartTotalValue.textContent = String(total);
    legendApproved.textContent = `${approved} (${pctWidth(approved, total)})`;
    legendReview.textContent = `${manualReview} (${pctWidth(manualReview, total)})`;
    legendFlagged.textContent = `${flagged} (${pctWidth(flagged, total)})`;

    barApproved.style.width = pctWidth(approved, total);
    barReview.style.width = pctWidth(manualReview, total);
    barFlagged.style.width = pctWidth(flagged, total);

    chartEmptyNote.hidden = total > 0;

    if (total === 0) {
      setSegment(arcApproved, 0, 0);
      setSegment(arcReview, 0, 0);
      setSegment(arcFlagged, 0, 0);
      return;
    }

    const approvedLen = (approved / total) * CIRCUMFERENCE;
    const reviewLen = (manualReview / total) * CIRCUMFERENCE;
    const flaggedLen = (flagged / total) * CIRCUMFERENCE;

    setSegment(arcApproved, approvedLen, 0);
    setSegment(arcReview, reviewLen, approvedLen);
    setSegment(arcFlagged, flaggedLen, approvedLen + reviewLen);
  }

  function createDecisionBadge(decision) {
    const span = document.createElement("span");
    span.textContent = decision;
    if (decision === "Approved") {
      span.className = "badge badge-verified";
    } else if (decision === "Flagged") {
      span.className = "badge badge-flagged";
    } else {
      span.className = "badge badge-ready";
    }
    return span;
  }

  function renderRecentActivity(rows) {
    recentActivityBody.textContent = "";
    if (!rows || rows.length === 0) {
      recentEmpty.hidden = false;
      recentTableWrap.hidden = true;
      return;
    }

    recentEmpty.hidden = true;
    recentTableWrap.hidden = false;

    for (const row of rows) {
      const tr = document.createElement("tr");

      const fileTd = document.createElement("td");
      const primary = document.createElement("div");
      primary.className = "cell-primary";
      primary.textContent = row.filename;
      const sub = document.createElement("div");
      sub.className = "cell-sub";
      sub.textContent = `${row.image_format} • ${row.width}×${row.height}`;
      fileTd.append(primary, sub);

      const labelTd = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = row.label;
      labelTd.appendChild(code);

      const confTd = document.createElement("td");
      confTd.textContent = `${(Number(row.confidence) * 100).toFixed(1)}%`;

      const decisionTd = document.createElement("td");
      decisionTd.appendChild(createDecisionBadge(row.decision));

      const timeTd = document.createElement("td");
      timeTd.className = "cell-sub";
      timeTd.textContent = row.created_at;

      tr.append(fileTd, labelTd, confTd, decisionTd, timeTd);
      recentActivityBody.appendChild(tr);
    }
  }

  async function refreshDashboard() {
    if (!refreshStatsBtn) return;
    refreshStatsBtn.disabled = true;
    refreshStatsBtn.textContent = "Refreshing…";
    try {
      const response = await fetch("/api/stats");
      if (!response.ok) return;
      const data = await response.json();
      renderStats(data.stats);
      renderRecentActivity(data.recent_activity);
    } finally {
      refreshStatsBtn.disabled = false;
      refreshStatsBtn.textContent = "Refresh Stats";
    }
  }

  if (statsNode) {
    try {
      renderStats(JSON.parse(statsNode.textContent || "{}"));
    } catch (_err) {
      renderStats({ total: 0, approved: 0, flagged: 0, manual_review: 0 });
    }
  }

  if (refreshStatsBtn) {
    refreshStatsBtn.addEventListener("click", refreshDashboard);
  }
})();
