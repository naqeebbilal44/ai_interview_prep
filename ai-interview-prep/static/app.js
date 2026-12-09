(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    question: null,
    feedback: null,
    filters: { roleId: "ai-engineer", customRole: "", difficulty: "", sessionLength: 5 },
    seen: [],
    session: { length: 5, served: 0, scores: {} },
    hint: 0,
    helpLoading: false,
    modelAnswer: "",
    modelAnswerLoading: false,
    timer: null,
    loadingTimer: null,
    startedAt: 0,
    elapsed: 0,
    submitting: false,
    viewingHistory: false,
  };

  const els = {
    provider: $("providerBadge"),
    role: $("roleSelect"),
    customRoleField: $("customRoleField"),
    customRole: $("customRoleInput"),
    difficulty: $("difficultySelect"),
    sessionLength: $("sessionLengthSelect"),
    startBtn: $("startBtn"),
    newSessionBtn: $("newSessionBtn"),
    catalogHint: $("catalogHint"),
    emptyState: $("emptyState"),
    loadingState: $("loadingState"),
    loadingText: $("loadingText"),
    questionCard: $("questionCard"),
    feedbackPanel: $("feedbackPanel"),
    qRole: $("qRole"),
    qFocus: $("qFocus"),
    qDifficulty: $("qDifficulty"),
    qProgress: $("qProgress"),
    qTitle: $("qTitle"),
    qPrompt: $("qPrompt"),
    qTags: $("qTags"),
    qTimer: $("qTimer"),
    answer: $("answerInput"),
    wordCount: $("wordCount"),
    submitBtn: $("submitBtn"),
    helpBtn: $("helpBtn"),
    hintBtn: $("hintBtn"),
    skipBtn: $("skipBtn"),
    hintBox: $("hintBox"),
    hintText: $("hintText"),
    helpBox: $("helpBox"),
    helpEncouragement: $("helpEncouragement"),
    helpList: $("helpList"),
    helpNext: $("helpNext"),
    helpAnswerBtn: $("helpAnswerBtn"),
    helpAnswer: $("helpAnswer"),
    helpAnswerText: $("helpAnswerText"),
    scoreRing: $("scoreRing"),
    scoreValue: $("scoreValue"),
    verdict: $("feedbackVerdict"),
    summary: $("feedbackSummary"),
    reviewRole: $("reviewRole"),
    reviewTime: $("reviewTime"),
    reviewProvider: $("reviewProvider"),
    degradedNotice: $("degradedNotice"),
    sessionSummary: $("sessionSummary"),
    sessionSummaryTitle: $("sessionSummaryTitle"),
    sessionSummaryText: $("sessionSummaryText"),
    sessionBars: $("sessionBars"),
    strengths: $("strengthsList"),
    gaps: $("gapsList"),
    followUps: $("followUpList"),
    nextSteps: $("nextStepsList"),
    modelAnswer: $("modelAnswer"),
    modelAnswerText: $("modelAnswerText"),
    nextBtn: $("nextBtn"),
    retryBtn: $("retryBtn"),
    statTotal: $("statTotal"),
    statAvg: $("statAvg"),
    roleStats: $("roleStats"),
    historyList: $("historyList"),
    clearHistoryBtn: $("clearHistoryBtn"),
    toast: $("toast"),
  };

  let toastTimer = null;

  // ---------------------------------------------------------------- helpers

  function toast(message) {
    els.toast.textContent = message;
    els.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => els.toast.classList.remove("show"), 4200);
  }

  async function api(path, options = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 60000);
    try {
      const resp = await fetch(path, {
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        ...options,
      });
      let data = null;
      try {
        data = await resp.json();
      } catch (_) {
        data = null;
      }
      if (!resp.ok) {
        const detail = data && data.detail ? data.detail : `Request failed (${resp.status})`;
        throw new Error(detail);
      }
      return data;
    } catch (err) {
      if (err && err.name === "AbortError") {
        throw new Error("The request timed out. Check that the server is running and try again.");
      }
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  function formatTime(totalSeconds) {
    const s = Math.max(0, Math.floor(totalSeconds));
    const m = Math.floor(s / 60);
    const sec = s % 60;
    return String(m).padStart(2, "0") + ":" + String(sec).padStart(2, "0");
  }

  function providerName(provider) {
    const names = { openai: "OpenAI", anthropic: "Anthropic", groq: "Groq", mock: "Demo" };
    return names[provider] || provider;
  }

  function scoreClass(score) {
    if (score >= 7.5) return "high";
    if (score >= 5) return "mid";
    return "low";
  }

  // ---------------------------------------------------------------- role

  function isCustomRole() {
    return els.role.value === "__custom__";
  }

  function syncCustomRoleField() {
    const custom = isCustomRole();
    els.customRoleField.classList.toggle("hidden", !custom);
    if (custom) els.customRole.focus();
  }

  function resolvedRole() {
    if (isCustomRole()) {
      const custom = els.customRole.value.trim();
      if (!custom) return null;
      return { role: custom, roleId: null };
    }
    const preset = (state.config && state.config.roles ? state.config.roles : []).find(
      (item) => item.id === els.role.value
    );
    if (!preset) return null;
    return { role: preset.label, roleId: preset.id };
  }

  // ---------------------------------------------------------------- timer

  function startTimer() {
    stopTimer();
    state.startedAt = Date.now();
    state.elapsed = 0;
    els.qTimer.textContent = "00:00";
    state.timer = setInterval(() => {
      state.elapsed = (Date.now() - state.startedAt) / 1000;
      els.qTimer.textContent = formatTime(state.elapsed);
    }, 1000);
  }

  function stopTimer() {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
    state.elapsed = state.startedAt ? (Date.now() - state.startedAt) / 1000 : state.elapsed;
  }

  // ---------------------------------------------------------------- session

  function resetSession() {
    state.seen = [];
    state.session.length = Number(els.sessionLength.value) || 5;
    state.session.served = 0;
    state.session.scores = {};
    updateProgress();
    hideSessionSummary();
  }

  function startSession() {
    resetSession();
    loadQuestion();
  }

  function updateProgress() {
    const length = state.session.length || 5;
    const current = Math.min(Math.max(state.session.served, 1), length);
    els.qProgress.textContent = `Question ${current} of ${length}`;
  }

  function recordScore(question, score) {
    if (!question || !question.id) return;
    state.session.scores[question.id] = Number(score) || 0;
  }

  function sessionComplete() {
    return state.session.served >= state.session.length;
  }

  function hideSessionSummary() {
    els.sessionSummary.classList.add("hidden");
    els.sessionBars.innerHTML = "";
    els.nextBtn.textContent = "Next question";
  }

  function renderSessionSummary() {
    if (!sessionComplete()) {
      hideSessionSummary();
      return;
    }
    const values = Object.values(state.session.scores);
    const answered = values.length;
    const average = answered ? values.reduce((a, b) => a + b, 0) / answered : 0;
    const role = (state.question && state.question.role) || "your target role";

    els.sessionSummaryTitle.textContent =
      answered === state.session.length
        ? "Session complete"
        : `Session complete — ${answered}/${state.session.length} answered`;
    els.sessionSummaryText.textContent = answered
      ? `Average score ${average.toFixed(1)}/10 across ${answered} question${answered === 1 ? "" : "s"} for ${role}.`
      : `You skipped all ${state.session.length} questions. Start a new session when you're ready.`;

    els.sessionBars.innerHTML = "";
    values.forEach((score) => {
      const bar = document.createElement("i");
      bar.style.height = Math.max(6, Math.min(42, score * 4.2)) + "px";
      bar.title = `${Number(score).toFixed(0)}/10`;
      els.sessionBars.appendChild(bar);
    });
    els.sessionSummary.classList.remove("hidden");
    els.nextBtn.textContent = "Start new session";
  }

  // ---------------------------------------------------------------- loading

  function showLoading(role) {
    stopTimer();
    els.emptyState.classList.add("hidden");
    els.questionCard.classList.add("hidden");
    els.feedbackPanel.classList.add("hidden");
    els.loadingState.classList.remove("hidden");
    els.loadingText.textContent = state.config && state.config.generation.enabled
      ? `Writing realistic questions for ${role}…`
      : `Finding questions for ${role}…`;
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function scheduleLoading(role) {
    clearTimeout(state.loadingTimer);
    state.loadingTimer = setTimeout(() => showLoading(role), 250);
  }

  function cancelLoading() {
    clearTimeout(state.loadingTimer);
    state.loadingTimer = null;
  }

  function hideLoading() {
    cancelLoading();
    els.loadingState.classList.add("hidden");
  }

  // ---------------------------------------------------------------- question

  function renderQuestion(question) {
    cancelLoading();
    hideLoading();
    state.question = question;
    state.viewingHistory = false;

    els.emptyState.classList.add("hidden");
    els.feedbackPanel.classList.add("hidden");
    els.questionCard.classList.remove("hidden");

    els.qRole.textContent = question.role || "General";
    els.qFocus.textContent = question.focus || "General";
    els.qDifficulty.textContent = question.difficulty;
    els.qDifficulty.className = "pill difficulty " + question.difficulty;
    els.qTitle.textContent = question.title;
    els.qPrompt.textContent = question.prompt;

    els.qTags.innerHTML = "";
    const source = document.createElement("span");
    source.className = "tag source" + (question.source === "curated" ? " curated" : "");
    source.textContent = question.source === "ai" ? "AI-generated" : "Curated";
    els.qTags.appendChild(source);
    (question.tags || []).forEach((tag) => {
      const span = document.createElement("span");
      span.className = "tag";
      span.textContent = tag;
      els.qTags.appendChild(span);
    });

    els.answer.value = "";
    updateWordCount();
    resetHint();
    resetHelp();
    updateProgress();
    startTimer();

    if (question.difficulty_relaxed) {
      toast(`No ${state.filters.difficulty} questions here — showing a ${question.difficulty} one.`);
    }

    els.answer.focus({ preventScroll: true });
  }

  function resetHint() {
    state.hint = 0;
    els.hintBox.classList.add("hidden");
    els.hintText.textContent = "";
    els.hintBtn.textContent = "Reveal hint";
    els.hintBtn.disabled = false;
  }

  async function loadQuestion() {
    const target = resolvedRole();
    if (!target) {
      toast("Choose a role, or type the role you are interviewing for.");
      if (isCustomRole()) els.customRole.focus();
      return;
    }
    if (sessionComplete()) resetSession();

    els.startBtn.disabled = true;
    scheduleLoading(target.role);
    try {
      const data = await api("/api/question", {
        method: "POST",
        body: JSON.stringify({
          role: target.role,
          role_id: target.roleId,
          difficulty: state.filters.difficulty || null,
          exclude: state.seen.slice(-30),
        }),
      });
      hideLoading();
      const question = data.question;
      if (question && question.id) {
        state.seen.push(question.id);
        if (state.seen.length > 40) state.seen = state.seen.slice(-40);
      }
      state.session.served += 1;
      renderQuestion(question);
      if (state.config && state.config.generation.enabled && data.source === "curated" && data.note) {
        toast(data.note);
      }
    } catch (err) {
      hideLoading();
      els.emptyState.classList.toggle("hidden", Boolean(state.question) || Boolean(state.feedback));
      els.questionCard.classList.toggle("hidden", !state.question);
      els.feedbackPanel.classList.toggle("hidden", !state.feedback);
      toast(err.message);
    } finally {
      els.startBtn.disabled = false;
    }
  }

  async function revealHint() {
    if (!state.question) return;
    try {
      const data = await api(`/api/questions/${encodeURIComponent(state.question.id)}/hint?index=${state.hint}`);
      if (!data.hint) {
        toast("No hints for this question.");
        return;
      }
      els.hintBox.classList.remove("hidden");
      els.hintText.textContent = data.hint;
      state.hint = data.index + 1;
      if (state.hint >= data.total) {
        els.hintBtn.textContent = "All hints shown";
        els.hintBtn.disabled = true;
      } else {
        els.hintBtn.textContent = `Another hint (${state.hint + 1}/${data.total})`;
      }
    } catch (err) {
      toast(err.message);
    }
  }

  function updateWordCount() {
    const words = els.answer.value.trim().split(/\s+/).filter(Boolean).length;
    els.wordCount.textContent = words + (words === 1 ? " word" : " words");
  }

  // ---------------------------------------------------------------- AI help

  function resetModelAnswer() {
    state.modelAnswer = "";
    state.modelAnswerLoading = false;
    els.helpAnswer.classList.add("hidden");
    els.helpAnswerText.textContent = "";
    els.helpAnswerBtn.textContent = "Show a model answer";
    els.helpAnswerBtn.classList.remove("loading");
    els.helpAnswerBtn.disabled = false;
  }

  function resetHelp() {
    state.helpLoading = false;
    els.helpBox.classList.add("hidden");
    els.helpEncouragement.textContent = "";
    els.helpList.innerHTML = "";
    els.helpNext.textContent = "";
    els.helpBtn.textContent = "I'm stuck — get AI help";
    els.helpBtn.classList.remove("loading");
    els.helpBtn.disabled = false;
    resetModelAnswer();
    els.helpAnswerBtn.classList.add("hidden");
  }

  function renderHelp(advice) {
    if (!advice) return;
    els.helpEncouragement.textContent = advice.encouragement || "";
    els.helpList.innerHTML = "";
    (advice.approach || []).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      els.helpList.appendChild(li);
    });
    els.helpNext.textContent = advice.next_step || "";
    els.helpBox.classList.remove("hidden");
    // The help box sits above the answer area, so bring it into view after it opens.
    requestAnimationFrame(() => {
      els.helpBox.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  async function getHelp() {
    if (!state.question || state.helpLoading) return;
    const questionId = state.question.id;
    state.helpLoading = true;
    resetModelAnswer();
    els.helpAnswerBtn.classList.add("hidden");
    els.helpBtn.textContent = "Getting coach guidance…";
    els.helpBtn.classList.add("loading");
    els.helpBtn.disabled = true;
    // Show the box immediately so the click always produces visible feedback.
    els.helpEncouragement.textContent = "Thinking about how to approach this question…";
    els.helpList.innerHTML = "";
    els.helpNext.textContent = "";
    els.helpBox.classList.remove("hidden");
    requestAnimationFrame(() => {
      els.helpBox.scrollIntoView({ behavior: "smooth", block: "center" });
    });
    const role = state.question.role || (resolvedRole() || {}).role || "";
    try {
      const data = await api(`/api/questions/${encodeURIComponent(questionId)}/help`, {
        method: "POST",
        body: JSON.stringify({ answer: els.answer.value.trim(), role }),
      });
      if (!state.question || state.question.id !== questionId) return;
      if (!data || !data.advice) {
        throw new Error("The coach returned an empty response. Please try again.");
      }
      renderHelp(data.advice);
      els.helpAnswerBtn.classList.remove("hidden");
      if (data.degraded) {
        toast("The live AI was unavailable, so this guidance uses the offline coach.");
      }
    } catch (err) {
      if (!state.question || state.question.id !== questionId) return;
      els.helpEncouragement.textContent = "I couldn't load coach guidance.";
      els.helpNext.textContent = err.message;
      toast(err.message);
    } finally {
      state.helpLoading = false;
      els.helpBtn.textContent = "I'm stuck — get AI help";
      els.helpBtn.classList.remove("loading");
      els.helpBtn.disabled = false;
    }
  }

  async function getModelAnswer() {
    if (!state.question || state.modelAnswerLoading) return;

    if (state.modelAnswer) {
      const isHidden = els.helpAnswer.classList.contains("hidden");
      els.helpAnswer.classList.toggle("hidden", !isHidden);
      els.helpAnswerBtn.textContent = isHidden ? "Hide model answer" : "Show model answer";
      return;
    }

    const questionId = state.question.id;
    state.modelAnswerLoading = true;
    els.helpAnswerBtn.textContent = "Writing a sample answer…";
    els.helpAnswerBtn.classList.add("loading");
    els.helpAnswerBtn.disabled = true;
    const role = state.question.role || (resolvedRole() || {}).role || "";
    try {
      const data = await api(`/api/questions/${encodeURIComponent(questionId)}/model-answer`, {
        method: "POST",
        body: JSON.stringify({ role }),
      });
      if (!state.question || state.question.id !== questionId) return;
      if (!data || !data.answer) {
        throw new Error("The AI returned an empty answer. Please try again.");
      }
      state.modelAnswer = data.answer;
      els.helpAnswerText.textContent = data.answer;
      els.helpAnswer.classList.remove("hidden");
      els.helpAnswerBtn.textContent = "Hide model answer";
      if (data.degraded) {
        toast("The live AI was unavailable, so this sample answer uses the offline coach.");
      }
    } catch (err) {
      if (!state.question || state.question.id !== questionId) return;
      toast(err.message);
      els.helpAnswerBtn.textContent = "Show a model answer";
    } finally {
      state.modelAnswerLoading = false;
      els.helpAnswerBtn.classList.remove("loading");
      els.helpAnswerBtn.disabled = false;
    }
  }

  // ---------------------------------------------------------------- submit

  async function submitAnswer() {
    if (state.submitting || !state.question) return;

    const answer = els.answer.value.trim();
    const words = answer.split(/\s+/).filter(Boolean).length;
    if (words < 5) {
      toast("Write at least a sentence or two before asking for feedback.");
      els.answer.focus();
      return;
    }

    state.submitting = true;
    els.submitBtn.classList.add("loading");
    els.submitBtn.disabled = true;
    els.hintBtn.disabled = true;
    els.skipBtn.disabled = true;

    const role = state.question.role || (resolvedRole() || {}).role || "General";

    try {
      const data = await api("/api/evaluate", {
        method: "POST",
        body: JSON.stringify({
          question_id: state.question.id,
          answer: answer,
          role: role,
        }),
      });
      stopTimer();
      recordScore(state.question, (data.feedback || {}).overall_score);
      renderFeedback(data, state.elapsed);
      refreshStats();
      refreshHistory();
    } catch (err) {
      toast(err.message);
    } finally {
      state.submitting = false;
      els.submitBtn.classList.remove("loading");
      els.submitBtn.disabled = false;
      els.skipBtn.disabled = false;
      els.hintBtn.disabled = els.hintBtn.textContent === "All hints shown";
    }
  }

  function renderFeedback(data, elapsedSeconds) {
    state.feedback = data.feedback;
    const fb = data.feedback;
    const questionRole =
      (data.question && data.question.role) || (state.question && state.question.role) || "General";

    els.questionCard.classList.add("hidden");
    els.emptyState.classList.add("hidden");
    hideLoading();
    els.feedbackPanel.classList.remove("hidden");

    const score = Number(fb.overall_score) || 0;
    els.scoreValue.textContent = score;
    els.scoreRing.style.setProperty("--pct", Math.max(0, Math.min(100, score * 10)));
    els.scoreRing.style.setProperty(
      "--ring",
      score >= 7.5 ? "var(--accent)" : score >= 5 ? "var(--warn)" : "var(--danger)"
    );

    els.verdict.textContent = fb.verdict || "Review complete";
    els.summary.textContent = fb.summary || "";
    els.reviewRole.textContent = questionRole;
    els.reviewTime.textContent = "Answered in " + formatTime(elapsedSeconds || 0);
    els.reviewProvider.textContent = data.degraded
      ? "Offline fallback · " + data.model
      : `${providerName(data.provider)} · ${data.model}`;

    if (data.degraded) {
      els.degradedNotice.classList.remove("hidden");
      els.degradedNotice.textContent =
        "The live AI service could not be reached, so this review uses the offline heuristic coach. " +
        (data.note || "");
    } else {
      els.degradedNotice.classList.add("hidden");
      els.degradedNotice.textContent = "";
    }

    fillList(els.strengths, fb.strengths);
    fillList(els.gaps, fb.gaps);
    fillList(els.followUps, fb.follow_up_questions);
    fillList(els.nextSteps, fb.next_steps);
    els.modelAnswerText.textContent = fb.model_answer || "";
    els.modelAnswer.open = false;

    if (state.viewingHistory) {
      hideSessionSummary();
    } else {
      renderSessionSummary();
    }

    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function fillList(listEl, items) {
    listEl.innerHTML = "";
    (items || []).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      listEl.appendChild(li);
    });
  }

  // ---------------------------------------------------------------- stats

  async function refreshStats() {
    try {
      const stats = await api("/api/stats");
      els.statTotal.textContent = stats.total;
      els.statAvg.textContent = stats.average === null ? "–" : stats.average.toFixed(1);

      els.roleStats.innerHTML = "";
      const rows = stats.by_role || [];
      if (!rows.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "Answer a question to start tracking.";
        els.roleStats.appendChild(empty);
        return;
      }
      rows.forEach((row) => {
        const label = document.createElement("span");
        label.textContent = row.role;
        label.title = row.role;
        const value = document.createElement("b");
        value.textContent = row.average.toFixed(1);
        const bar = document.createElement("div");
        bar.className = "bar";
        const fill = document.createElement("i");
        fill.style.width = Math.max(4, Math.min(100, row.average * 10)) + "%";
        bar.appendChild(fill);
        const rowEl = document.createElement("div");
        rowEl.className = "cat-row";
        rowEl.appendChild(label);
        rowEl.appendChild(value);
        rowEl.appendChild(bar);
        els.roleStats.appendChild(rowEl);
      });
    } catch (_) {
      /* stats are best-effort */
    }
  }

  async function refreshHistory() {
    try {
      const data = await api("/api/history?limit=12");
      els.historyList.innerHTML = "";
      if (!data.attempts.length) {
        const li = document.createElement("li");
        li.className = "history-empty";
        li.textContent = "No attempts yet.";
        els.historyList.appendChild(li);
        return;
      }
      data.attempts.forEach((attempt) => {
        const li = document.createElement("li");
        li.className = "history-item";
        li.title = attempt.title;

        const copy = document.createElement("div");
        const title = document.createElement("div");
        title.className = "history-title";
        title.textContent = attempt.title;
        const sub = document.createElement("div");
        sub.className = "history-sub";
        sub.textContent = `${attempt.role} · ${attempt.focus || attempt.difficulty}`;
        copy.appendChild(title);
        copy.appendChild(sub);

        const score = document.createElement("span");
        score.className = "history-score " + scoreClass(attempt.score);
        score.textContent = Number(attempt.score).toFixed(0);

        li.appendChild(copy);
        li.appendChild(score);
        li.addEventListener("click", () => openAttempt(attempt.id));
        els.historyList.appendChild(li);
      });
    } catch (_) {
      /* history is best-effort */
    }
  }

  async function openAttempt(attemptId) {
    try {
      const attempt = (await api(`/api/attempts/${attemptId}`)).attempt;
      let question = {
        id: attempt.question_id,
        title: attempt.title,
        role: attempt.role,
        focus: attempt.focus,
        difficulty: attempt.difficulty,
        prompt: "",
        tags: [],
        source: "curated",
      };
      try {
        const data = await api(`/api/questions/${encodeURIComponent(attempt.question_id)}`);
        question = Object.assign(question, data.question);
      } catch (_) {
        /* question may no longer exist; feedback is still viewable */
      }
      question.role = attempt.role || question.role;
      question.focus = attempt.focus || question.focus || "General";

      stopTimer();
      hideLoading();
      state.question = question;
      state.viewingHistory = true;
      state.feedback = attempt.feedback;

      els.emptyState.classList.add("hidden");
      els.questionCard.classList.add("hidden");
      renderFeedback(
        {
          feedback: attempt.feedback,
          question: question,
          provider: attempt.provider,
          model: "saved attempt",
          degraded: false,
          note: "",
        },
        0
      );
      els.reviewTime.textContent = new Date(attempt.created_at).toLocaleString();
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      toast(err.message);
    }
  }

  // ---------------------------------------------------------------- actions

  function retryQuestion() {
    if (!state.question) return;
    renderQuestion(state.question);
    els.answer.focus();
  }

  async function clearHistory() {
    if (!confirm("Clear all saved attempts and progress?")) return;
    try {
      await api("/api/history", { method: "DELETE" });
      await refreshHistory();
      await refreshStats();
      toast("History cleared.");
    } catch (err) {
      toast(err.message);
    }
  }

  function applyFiltersFromSelects() {
    state.filters.roleId = els.role.value;
    state.filters.customRole = els.customRole.value.trim();
    state.filters.difficulty = els.difficulty.value;
    state.filters.sessionLength = Number(els.sessionLength.value) || 5;
    try {
      localStorage.setItem("aiInterviewPrepFilters", JSON.stringify(state.filters));
    } catch (_) {
      /* ignore */
    }
  }

  // ---------------------------------------------------------------- init

  async function init() {
    try {
      const saved =
        localStorage.getItem("aiInterviewPrepFilters") ||
        localStorage.getItem("interviewCoachFilters");
      if (saved) {
        const parsed = JSON.parse(saved);
        state.filters.roleId = parsed.roleId || state.filters.roleId;
        state.filters.customRole = parsed.customRole || "";
        state.filters.difficulty = parsed.difficulty || "";
        state.filters.sessionLength = Number(parsed.sessionLength) || state.filters.sessionLength;
      }
    } catch (_) {
      /* ignore */
    }

    try {
      const config = await api("/api/config");
      state.config = config;

      config.roles.forEach((role) => {
        const opt = document.createElement("option");
        opt.value = role.id;
        opt.textContent = role.label;
        opt.title = role.description;
        els.role.appendChild(opt);
      });
      const customOpt = document.createElement("option");
      customOpt.value = "__custom__";
      customOpt.textContent = "Other role…";
      els.role.appendChild(customOpt);

      if (Array.isArray(config.session_lengths) && config.session_lengths.length) {
        els.sessionLength.innerHTML = "";
        config.session_lengths.forEach((n) => {
          const opt = document.createElement("option");
          opt.value = String(n);
          opt.textContent = `${n} questions`;
          els.sessionLength.appendChild(opt);
        });
      }

      const known = config.roles.some((role) => role.id === state.filters.roleId);
      if (state.filters.customRole) {
        els.role.value = "__custom__";
        els.customRole.value = state.filters.customRole;
      } else {
        els.role.value = known ? state.filters.roleId : config.roles[0].id;
      }
      els.difficulty.value = state.filters.difficulty;

      const sessionOptions = Array.from(els.sessionLength.options).map((opt) => opt.value);
      els.sessionLength.value = sessionOptions.includes(String(state.filters.sessionLength))
        ? String(state.filters.sessionLength)
        : sessionOptions[0] || "5";
      syncCustomRoleField();

      const provider = config.provider;
      els.provider.textContent = provider.demo
        ? "Demo mode · curated questions"
        : `${providerName(provider.provider)} · ${provider.model}`;
      els.provider.title = provider.note || provider.model;
      els.provider.classList.toggle("demo", provider.demo);

      els.catalogHint.textContent = config.generation.enabled
        ? "AI writes questions for your role, with curated fallbacks."
        : `Demo mode: curated questions for ${config.roles.length} roles. Add an API key for AI-written questions.`;
    } catch (err) {
      toast("Could not load app configuration: " + err.message);
    }

    await Promise.all([refreshStats(), refreshHistory()]);
    applyFiltersFromSelects();
    startSession();
  }

  // ---------------------------------------------------------------- events

  els.startBtn.addEventListener("click", () => {
    applyFiltersFromSelects();
    startSession();
  });

  els.newSessionBtn.addEventListener("click", () => {
    applyFiltersFromSelects();
    startSession();
    toast("New session started.");
  });

  els.role.addEventListener("change", () => {
    syncCustomRoleField();
    applyFiltersFromSelects();
  });
  els.customRole.addEventListener("input", applyFiltersFromSelects);
  els.difficulty.addEventListener("change", applyFiltersFromSelects);
  els.sessionLength.addEventListener("change", applyFiltersFromSelects);

  els.submitBtn.addEventListener("click", submitAnswer);
  els.helpBtn.addEventListener("click", getHelp);
  els.helpAnswerBtn.addEventListener("click", getModelAnswer);
  els.hintBtn.addEventListener("click", revealHint);
  els.skipBtn.addEventListener("click", () => {
    if (sessionComplete()) resetSession();
    loadQuestion();
  });
  els.nextBtn.addEventListener("click", () => {
    if (sessionComplete()) resetSession();
    loadQuestion();
  });
  els.retryBtn.addEventListener("click", retryQuestion);
  els.clearHistoryBtn.addEventListener("click", clearHistory);
  els.answer.addEventListener("input", updateWordCount);
  els.answer.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
      event.preventDefault();
      submitAnswer();
    }
  });
  els.customRole.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      applyFiltersFromSelects();
      startSession();
    }
  });

  init();
})();
