(() => {
  "use strict";

  const state = {
    config: null,
    samples: [],
    activeSampleId: null,
    activeView: "chunks",
    chunkMode: "transformed",
    filterText: "",
    selectedChunkIdx: null,
    chunks: [],
    stats: {
      chunk_count: 0,
      total_tokens: 0,
      total_chars: 0,
      min_tokens: 0,
      max_tokens: 0,
      avg_tokens: 0,
      heading_counts: {},
      max_heading_level: 0,
    },
    pageUpdateReport: null,
    pageAuditReport: null,
    tomlConfig: "",
    durationMs: 0,
    tocLocale: "default",
    sinkTarget: "none",
    debounceTimer: null,
    toastTimer: null,
    inFlightController: null,
    cmdkIndex: 0,
    cmdkFiltered: [],
  };

  const els = {
    versionTag: document.getElementById("versionTag"),
    statChunks: document.getElementById("statChunks"),
    statTokens: document.getElementById("statTokens"),
    statDuration: document.getElementById("statDuration"),
    validationBanner: document.getElementById("validationBanner"),
    controlRail: document.getElementById("controlRail"),
    drawerToggleBtn: document.getElementById("drawerToggleBtn"),
    drawerCloseBtn: document.getElementById("drawerCloseBtn"),
    drawerBackdrop: document.getElementById("drawerBackdrop"),
    exportJsonlBtn: document.getElementById("exportJsonlBtn"),
    exportJsonBtn: document.getElementById("exportJsonBtn"),
    copyIdsBtn: document.getElementById("copyIdsBtn"),
    sampleSelect: document.getElementById("sampleSelect"),
    uploadMdBtn: document.getElementById("uploadMdBtn"),
    uploadMdInput: document.getElementById("uploadMdInput"),
    sourceNameInput: document.getElementById("sourceNameInput"),
    clearEditorBtn: document.getElementById("clearEditorBtn"),
    markdownInput: document.getElementById("markdownInput"),
    editorDropZone: document.getElementById("editorDropZone"),
    dropHint: document.getElementById("dropHint"),
    depthControl: document.getElementById("depthControl"),
    depthSummary: document.getElementById("depthSummary"),
    maxSizeInput: document.getElementById("maxSizeInput"),
    overlapInput: document.getElementById("overlapInput"),
    sizeUnitControl: document.getElementById("sizeUnitControl"),
    tokenizerControl: document.getElementById("tokenizerControl"),
    renameHeadersInput: document.getElementById("renameHeadersInput"),
    includePreambleInput: document.getElementById("includePreambleInput"),
    filterEmptyInput: document.getElementById("filterEmptyInput"),
    keepOriginalInput: document.getElementById("keepOriginalInput"),
    contextTemplateInput: document.getElementById("contextTemplateInput"),
    normalizeEnabledInput: document.getElementById("normalizeEnabledInput"),
    stripAccentsInput: document.getElementById("stripAccentsInput"),
    normLocaleControl: document.getElementById("normLocaleControl"),
    distStats: document.getElementById("distStats"),
    distBars: document.getElementById("distBars"),
    chunkFilterInput: document.getElementById("chunkFilterInput"),
    chunkViewMode: document.getElementById("chunkViewMode"),
    chunkList: document.getElementById("chunkList"),
    tocJsonInput: document.getElementById("tocJsonInput"),
    loadSampleTocBtn: document.getElementById("loadSampleTocBtn"),
    uploadTocBtn: document.getElementById("uploadTocBtn"),
    uploadTocInput: document.getElementById("uploadTocInput"),
    clearTocBtn: document.getElementById("clearTocBtn"),
    applyTocBtn: document.getElementById("applyTocBtn"),
    tocLocaleControl: document.getElementById("tocLocaleControl"),
    auditMaxConsecutiveInput: document.getElementById("auditMaxConsecutiveInput"),
    tocOverwriteInput: document.getElementById("tocOverwriteInput"),
    tocFallbackInput: document.getElementById("tocFallbackInput"),
    tocSortInput: document.getElementById("tocSortInput"),
    tocReportStrip: document.getElementById("tocReportStrip"),
    tocMatched: document.getElementById("tocMatched"),
    tocPreserved: document.getElementById("tocPreserved"),
    tocFallback: document.getElementById("tocFallback"),
    tocUnmatched: document.getElementById("tocUnmatched"),
    auditMeta: document.getElementById("auditMeta"),
    auditStatusBanner: document.getElementById("auditStatusBanner"),
    auditIssueList: document.getElementById("auditIssueList"),
    tomlPreview: document.getElementById("tomlPreview"),
    copyTomlBtn: document.getElementById("copyTomlBtn"),
    downloadTomlBtn: document.getElementById("downloadTomlBtn"),
    runPipelineBtn: document.getElementById("runPipelineBtn"),
    embedBaseUrlInput: document.getElementById("embedBaseUrlInput"),
    embedModelInput: document.getElementById("embedModelInput"),
    embedBatchSizeInput: document.getElementById("embedBatchSizeInput"),
    embedApiKeyInput: document.getElementById("embedApiKeyInput"),
    embedDimensionsInput: document.getElementById("embedDimensionsInput"),
    sinkTargetControl: document.getElementById("sinkTargetControl"),
    sqliteFields: document.getElementById("sqliteFields"),
    qdrantFields: document.getElementById("qdrantFields"),
    sinkCommonFields: document.getElementById("sinkCommonFields"),
    sqlitePathInput: document.getElementById("sqlitePathInput"),
    qdrantUrlInput: document.getElementById("qdrantUrlInput"),
    qdrantCollectionInput: document.getElementById("qdrantCollectionInput"),
    qdrantDistanceSelect: document.getElementById("qdrantDistanceSelect"),
    qdrantApiKeyInput: document.getElementById("qdrantApiKeyInput"),
    qdrantCreateCollectionInput: document.getElementById("qdrantCreateCollectionInput"),
    sinkUseOriginalInput: document.getElementById("sinkUseOriginalInput"),
    pipelineResultBanner: document.getElementById("pipelineResultBanner"),
    pipelineResultJson: document.getElementById("pipelineResultJson"),
    cmdkBtn: document.getElementById("cmdkBtn"),
    cmdkModal: document.getElementById("cmdkModal"),
    cmdkInput: document.getElementById("cmdkInput"),
    cmdkList: document.getElementById("cmdkList"),
    toast: document.getElementById("toast"),
  };

  function showToast(message) {
    els.toast.textContent = message;
    els.toast.hidden = false;
    window.clearTimeout(state.toastTimer);
    state.toastTimer = window.setTimeout(() => {
      els.toast.hidden = true;
    }, 2200);
  }

  async function copyToClipboard(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      showToast(`Copied ${label}`);
    } catch {
      showToast("Clipboard unavailable");
    }
  }

  function setSegmentedActive(container, attr, value) {
    container.querySelectorAll(".segmented__btn").forEach((btn) => {
      const match = btn.getAttribute(attr) === String(value);
      btn.classList.toggle("is-active", match);
      btn.setAttribute("aria-pressed", match ? "true" : "false");
    });
  }

  function syncControlsFromConfig() {
    const cfg = state.config;
    if (!cfg) return;

    setSegmentedActive(els.depthControl, "data-depth", cfg.chunk.depth);
    els.maxSizeInput.value = cfg.chunk.max_size ?? "";
    els.overlapInput.value = cfg.chunk.overlap ?? 0;
    setSegmentedActive(els.sizeUnitControl, "data-value", cfg.chunk.size_unit);
    setSegmentedActive(els.tokenizerControl, "data-value", cfg.chunk.tokenizer);

    els.renameHeadersInput.checked = Boolean(cfg.metadata.rename_headers);
    els.includePreambleInput.checked = Boolean(cfg.chunk.include_preamble);
    els.filterEmptyInput.checked = Boolean(cfg.chunk.filter_empty);
    els.keepOriginalInput.checked = Boolean(cfg.transform.keep_original);

    document.querySelectorAll("[data-policy]").forEach((group) => {
      const key = group.getAttribute("data-policy");
      setSegmentedActive(group, "data-value", cfg.transform[key]);
    });

    els.contextTemplateInput.value = cfg.transform.context_template ?? "";
    els.normalizeEnabledInput.checked = Boolean(cfg.transform.normalize.enabled);
    els.stripAccentsInput.checked = Boolean(cfg.transform.normalize.strip_accents);
    setSegmentedActive(els.normLocaleControl, "data-value", cfg.transform.normalize.locale);

    // Sync embed and sink defaults
    els.embedBaseUrlInput.value = cfg.embed.base_url || "";
    els.embedModelInput.value = cfg.embed.model || "";
    els.embedBatchSizeInput.value = cfg.embed.batch_size || 64;
    els.embedDimensionsInput.value = cfg.embed.dimensions ?? "";

    state.sinkTarget = cfg.sink.target || "none";
    setSegmentedActive(els.sinkTargetControl, "data-value", state.sinkTarget);
    els.sqlitePathInput.value = cfg.sink.sqlite.path || "md2rag.db";
    els.qdrantUrlInput.value = cfg.sink.qdrant.url || "http://localhost:6333";
    els.qdrantCollectionInput.value = cfg.sink.qdrant.collection || "md2rag";
    els.qdrantDistanceSelect.value = cfg.sink.qdrant.distance || "cosine";
    els.qdrantCreateCollectionInput.checked = Boolean(cfg.sink.qdrant.create_collection);
    els.sinkUseOriginalInput.checked = Boolean(cfg.sink.use_original_text);
    updateSinkVisibility();
  }

  function updateSinkVisibility() {
    els.sqliteFields.hidden = state.sinkTarget !== "sqlite";
    els.qdrantFields.hidden = state.sinkTarget !== "qdrant";
    els.sinkCommonFields.hidden = state.sinkTarget === "none";
  }

  function readOptionalPositiveInt(input) {
    const raw = input.value.trim();
    if (!raw) return null;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? Math.trunc(parsed) : null;
  }

  function readNonNegativeInt(input, fallback) {
    const raw = input.value.trim();
    if (!raw) return fallback;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? Math.trunc(parsed) : fallback;
  }

  function collectConfigFromControls() {
    const cfg = structuredClone(state.config);
    cfg.chunk.max_size = readOptionalPositiveInt(els.maxSizeInput);
    cfg.chunk.overlap = readNonNegativeInt(els.overlapInput, 0);
    cfg.chunk.include_preamble = els.includePreambleInput.checked;
    cfg.chunk.filter_empty = els.filterEmptyInput.checked;

    cfg.metadata.rename_headers = els.renameHeadersInput.checked;
    cfg.transform.keep_original = els.keepOriginalInput.checked;

    const tpl = els.contextTemplateInput.value;
    cfg.transform.context_template = tpl.length > 0 ? tpl : null;

    cfg.transform.normalize.enabled = els.normalizeEnabledInput.checked;
    cfg.transform.normalize.strip_accents = els.stripAccentsInput.checked;

    cfg.embed.base_url = els.embedBaseUrlInput.value.trim() || cfg.embed.base_url;
    cfg.embed.model = els.embedModelInput.value.trim() || cfg.embed.model;
    cfg.embed.batch_size = readNonNegativeInt(els.embedBatchSizeInput, cfg.embed.batch_size);
    cfg.embed.dimensions = readOptionalPositiveInt(els.embedDimensionsInput);

    cfg.sink.target = state.sinkTarget === "none" ? null : state.sinkTarget;
    cfg.sink.use_original_text = els.sinkUseOriginalInput.checked;
    cfg.sink.sqlite.path = els.sqlitePathInput.value.trim() || cfg.sink.sqlite.path;
    cfg.sink.qdrant.url = els.qdrantUrlInput.value.trim() || cfg.sink.qdrant.url;
    cfg.sink.qdrant.collection = els.qdrantCollectionInput.value.trim() || cfg.sink.qdrant.collection;
    cfg.sink.qdrant.distance = els.qdrantDistanceSelect.value;
    cfg.sink.qdrant.create_collection = els.qdrantCreateCollectionInput.checked;

    state.config = cfg;
    return cfg;
  }

  function scheduleChunkPreview(immediate = false) {
    window.clearTimeout(state.debounceTimer);
    if (immediate) {
      runChunkPreview();
    } else {
      state.debounceTimer = window.setTimeout(runChunkPreview, 180);
    }
  }

  async function runChunkPreview() {
    if (!state.config) return;
    const cfg = collectConfigFromControls();

    if (state.inFlightController) {
      state.inFlightController.abort();
    }
    const controller = new AbortController();
    state.inFlightController = controller;

    const tocText = els.tocJsonInput.value.trim();
    const auditMax = readOptionalPositiveInt(els.auditMaxConsecutiveInput);

    const payload = {
      markdown: els.markdownInput.value,
      source: els.sourceNameInput.value.trim() || "document.md",
      config: cfg,
      toc_json: tocText.length > 0 ? tocText : null,
      toc_locale: state.tocLocale,
      toc_overwrite: els.tocOverwriteInput.checked,
      toc_fallback_to_floor: els.tocFallbackInput.checked,
      toc_sort_by_page: els.tocSortInput.checked,
      audit_max_consecutive: auditMax,
    };

    try {
      const resp = await fetch("/api/chunk", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const data = await resp.json();
      if (!resp.ok) {
        showValidationError(data.error || `Request failed (${resp.status})`);
        return;
      }

      clearValidationError();
      state.chunks = data.chunks || [];
      state.stats = data.stats;
      state.pageUpdateReport = data.page_update_report;
      state.pageAuditReport = data.page_audit_report;
      state.tomlConfig = data.toml_config || "";
      state.durationMs = data.duration_ms || 0;

      renderReadout();
      renderDepthIndicator();
      renderDistribution();
      renderChunks();
      renderPageReports();
      renderToml();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      showValidationError(`Network error: ${err.message || err}`);
    }
  }

  function showValidationError(message) {
    els.validationBanner.textContent = message;
    els.validationBanner.hidden = false;
  }

  function clearValidationError() {
    els.validationBanner.hidden = true;
    els.validationBanner.textContent = "";
  }

  function renderReadout() {
    els.statChunks.textContent = String(state.stats.chunk_count);
    els.statTokens.textContent = String(state.stats.total_tokens);
    els.statDuration.textContent = state.durationMs.toFixed(state.durationMs < 10 ? 1 : 0);
  }

  function renderDepthIndicator() {
    const counts = (state.stats && state.stats.heading_counts) || {};
    const maxLevel = Number((state.stats && state.stats.max_heading_level) || 0);

    els.depthControl.querySelectorAll("[data-depth]").forEach((btn) => {
      const depth = Number(btn.getAttribute("data-depth"));
      const count = Number(counts[`h${depth}`] || 0);
      const isUnused = depth > maxLevel;
      btn.classList.toggle("is-unused", isUnused);
      if (count > 0) {
        const noun = count === 1 ? "heading" : "headings";
        btn.title = `H${depth}: ${count} ${noun} in document`;
      } else if (isUnused) {
        btn.title = `H${depth}: 0 in document (still applies to config)`;
      } else {
        btn.title = `H${depth}: 0 in document`;
      }
    });

    els.depthSummary.innerHTML = "";
    const present = [];
    for (let level = 1; level <= 6; level += 1) {
      const count = Number(counts[`h${level}`] || 0);
      if (count > 0) {
        present.push({ level, count });
      }
    }

    if (!present.length) {
      const empty = document.createElement("span");
      empty.className = "depth-summary__empty";
      empty.textContent = "No headings in document";
      els.depthSummary.appendChild(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    present.forEach(({ level, count }) => {
      const item = document.createElement("span");
      item.className = "depth-summary__item";

      const lvl = document.createElement("span");
      lvl.className = "depth-summary__lvl";
      lvl.textContent = `H${level}`;

      const val = document.createElement("span");
      val.className = "depth-summary__count";
      val.textContent = String(count);

      item.appendChild(lvl);
      item.appendChild(document.createTextNode(" "));
      item.appendChild(val);
      frag.appendChild(item);
    });
    els.depthSummary.appendChild(frag);
  }

  function renderDistribution() {
    const s = state.stats;
    els.distStats.textContent = `min ${s.min_tokens} · avg ${s.avg_tokens} · max ${s.max_tokens} tok`;
    els.distBars.innerHTML = "";

    if (!state.chunks.length) return;

    const maxSize = state.config?.chunk?.max_size || null;
    const scaleMax = Math.max(maxSize || 0, s.max_tokens || 1, 1);

    const frag = document.createDocumentFragment();
    state.chunks.forEach((chunk, idx) => {
      const bar = document.createElement("button");
      bar.type = "button";
      bar.className = "dist-bar";
      if (maxSize && chunk.token_count > maxSize) {
        bar.classList.add("dist-bar--over");
      }
      if (state.selectedChunkIdx === idx) {
        bar.classList.add("is-selected");
      }
      const pct = Math.max(10, Math.min(100, Math.round((chunk.token_count / scaleMax) * 100)));
      bar.style.height = `${pct}%`;
      const pathLabel = chunk.metadata.heading_path.length
        ? chunk.metadata.heading_path.join(" / ")
        : "Document root";
      bar.title = `#${idx} · ${chunk.token_count} tok · ${pathLabel}`;
      bar.setAttribute("aria-label", `Jump to chunk ${idx} (${chunk.token_count} tokens)`);
      bar.addEventListener("click", () => focusChunk(idx));
      frag.appendChild(bar);
    });
    els.distBars.appendChild(frag);
  }

  function focusChunk(idx) {
    state.selectedChunkIdx = idx;
    setActiveView("chunks");
    renderDistribution();

    const target = els.chunkList.querySelector(`[data-chunk-idx="${idx}"]`);
    els.chunkList.querySelectorAll(".chunk-row.is-highlighted").forEach((el) => {
      el.classList.remove("is-highlighted");
    });
    if (target) {
      target.classList.add("is-highlighted");
      target.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }

  function renderChunks() {
    els.chunkList.innerHTML = "";
    const query = state.filterText.trim().toLowerCase();

    const matched = state.chunks
      .map((chunk, idx) => ({ chunk, idx }))
      .filter(({ chunk }) => {
        if (!query) return true;
        const haystack = [
          chunk.text,
          chunk.original_text || "",
          chunk.metadata.heading_path.join(" "),
          chunk.id,
          chunk.content_hash,
        ]
          .join("\n")
          .toLowerCase();
        return haystack.includes(query);
      });

    if (!matched.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = state.chunks.length
        ? "No chunks match the current filter."
        : "No chunks produced. Add Markdown content or adjust filter settings.";
      els.chunkList.appendChild(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    matched.forEach(({ chunk, idx }) => {
      const row = document.createElement("article");
      row.className = "chunk-row";
      row.dataset.chunkIdx = String(idx);
      if (state.selectedChunkIdx === idx) {
        row.classList.add("is-highlighted");
      }

      const head = document.createElement("div");
      head.className = "chunk-row__head";

      const identity = document.createElement("div");
      identity.className = "chunk-row__identity";

      const idxEl = document.createElement("span");
      idxEl.className = "chunk-idx";
      idxEl.textContent = `#${idx}`;
      identity.appendChild(idxEl);

      const pathEl = document.createElement("span");
      if (chunk.metadata.heading_path.length) {
        pathEl.className = "chunk-path";
        pathEl.textContent = chunk.metadata.heading_path.join(" / ");
      } else {
        pathEl.className = "chunk-path chunk-path--empty";
        pathEl.textContent = "Preamble";
      }
      identity.appendChild(pathEl);

      if (chunk.metadata.page_number !== null && chunk.metadata.page_number !== undefined) {
        const pageTag = document.createElement("span");
        pageTag.className = "page-tag";
        pageTag.textContent = `p. ${chunk.metadata.page_number}`;
        identity.appendChild(pageTag);
      }

      const meta = document.createElement("div");
      meta.className = "chunk-row__meta";

      const counts = document.createElement("span");
      counts.textContent = `${chunk.token_count} tok · ${chunk.char_count} ch`;
      meta.appendChild(counts);

      const idBtn = document.createElement("button");
      idBtn.type = "button";
      idBtn.className = "copy-chip";
      idBtn.textContent = `id ${chunk.id.slice(0, 8)}`;
      idBtn.title = `Copy full UUID: ${chunk.id}`;
      idBtn.addEventListener("click", () => copyToClipboard(chunk.id, "chunk UUID"));
      meta.appendChild(idBtn);

      const hashBtn = document.createElement("button");
      hashBtn.type = "button";
      hashBtn.className = "copy-chip";
      hashBtn.textContent = `hash ${chunk.content_hash.slice(0, 8)}`;
      hashBtn.title = `Copy full BLAKE3 hash: ${chunk.content_hash}`;
      hashBtn.addEventListener("click", () => copyToClipboard(chunk.content_hash, "content hash"));
      meta.appendChild(hashBtn);

      head.appendChild(identity);
      head.appendChild(meta);
      row.appendChild(head);

      if (state.chunkMode === "json") {
        const pre = document.createElement("pre");
        pre.className = "chunk-row__json";
        pre.textContent = JSON.stringify(chunk, null, 2);
        row.appendChild(pre);
      } else if (state.chunkMode === "original") {
        if (chunk.original_text !== null && chunk.original_text !== undefined) {
          const body = document.createElement("pre");
          body.className = "chunk-row__body";
          body.textContent = chunk.original_text;
          row.appendChild(body);
        } else {
          const notice = document.createElement("div");
          notice.className = "chunk-row__notice";
          notice.textContent = "Original text omitted (enable Keep original in controls).";
          row.appendChild(notice);
        }
      } else {
        const body = document.createElement("pre");
        body.className = "chunk-row__body";
        body.textContent = chunk.text;
        row.appendChild(body);
      }

      frag.appendChild(row);
    });

    els.chunkList.appendChild(frag);
  }

  function renderPageReports() {
    const upd = state.pageUpdateReport;
    if (upd) {
      els.tocReportStrip.hidden = false;
      els.tocMatched.textContent = String(upd.matched_chunks);
      els.tocPreserved.textContent = String(upd.preserved_chunks);
      els.tocFallback.textContent = String(upd.fallback_chunks);
      els.tocUnmatched.textContent = String(upd.unmatched_chunks);
    } else {
      els.tocReportStrip.hidden = true;
    }

    const audit = state.pageAuditReport;
    els.auditIssueList.innerHTML = "";

    if (!audit) {
      els.auditMeta.textContent = "Add a TOC JSON or inline <!-- page: N --> markers to run page audit.";
      els.auditStatusBanner.hidden = true;
      return;
    }

    els.auditMeta.textContent = `${audit.issue_count} issue(s) across ${audit.total_chunks} chunk(s)`;
    els.auditStatusBanner.hidden = false;
    els.auditStatusBanner.className = "banner";

    if (audit.issue_count === 0) {
      els.auditStatusBanner.classList.add("banner--ok");
      els.auditStatusBanner.textContent = `Page audit clean — 0 issues detected across ${audit.total_chunks} chunks.`;
      return;
    }

    els.auditStatusBanner.classList.add("banner--warn");
    els.auditStatusBanner.textContent = `Detected ${audit.issue_count} page anomaly item(s). Select any row to inspect that chunk.`;

    const frag = document.createDocumentFragment();
    audit.issues.forEach((issue) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "issue-row";
      btn.addEventListener("click", () => focusChunk(issue.chunk_index));

      const head = document.createElement("div");
      head.className = "issue-row__head";

      const kind = document.createElement("span");
      kind.className = "issue-kind";
      kind.textContent = issue.kind;
      head.appendChild(kind);

      const idx = document.createElement("span");
      idx.className = "chunk-idx";
      idx.textContent = `#${issue.chunk_index}`;
      head.appendChild(idx);

      if (issue.heading_path && issue.heading_path.length) {
        const path = document.createElement("span");
        path.className = "chunk-path";
        path.textContent = issue.heading_path.join(" / ");
        head.appendChild(path);
      }

      const msg = document.createElement("div");
      msg.className = "issue-row__msg";
      msg.textContent = issue.message;

      btn.appendChild(head);
      btn.appendChild(msg);
      frag.appendChild(btn);
    });
    els.auditIssueList.appendChild(frag);
  }

  function renderToml() {
    els.tomlPreview.textContent = state.tomlConfig;
  }

  function setActiveView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".tab[data-view]").forEach((tab) => {
      const active = tab.getAttribute("data-view") === viewName;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });

    ["chunks", "pages", "toml", "pipeline"].forEach((name) => {
      const el = document.getElementById(`view-${name}`);
      if (!el) return;
      const active = name === viewName;
      el.hidden = !active;
      el.classList.toggle("is-active", active);
    });
  }

  function loadSampleById(sampleId, { autoLoadToc = false, silent = false } = {}) {
    const sample = state.samples.find((s) => s.id === sampleId);
    if (!sample) return Promise.resolve();

    state.activeSampleId = sample.id;
    state.selectedChunkIdx = null;
    els.sampleSelect.value = sample.id;
    els.sourceNameInput.value = sample.filename;
    els.markdownInput.value = sample.markdown;
    state.tocLocale = sample.default_locale || "default";
    setSegmentedActive(els.tocLocaleControl, "data-value", state.tocLocale);

    if (autoLoadToc && sample.toc_json) {
      els.tocJsonInput.value = sample.toc_json;
    } else if (!sample.toc_json) {
      els.tocJsonInput.value = "";
    }

    window.clearTimeout(state.debounceTimer);
    if (!silent) {
      showToast(`Loaded ${sample.label}`);
    }
    return runChunkPreview();
  }

  function applyPreset(presetName) {
    if (!state.config) return;

    if (presetName === "clean_rag") {
      state.config.chunk.depth = 4;
      state.config.chunk.max_size = 512;
      state.config.chunk.overlap = 64;
      state.config.chunk.size_unit = "tokens";
      state.config.chunk.tokenizer = "cl100k_base";
      state.config.metadata.rename_headers = false;
      state.config.transform.code_blocks = "keep";
      state.config.transform.tables = "keep";
      state.config.transform.links = "flatten";
      state.config.transform.images = "strip";
      state.config.transform.html = "flatten";
      state.config.transform.context_template = "{title} > {heading_path}\n\n{text}";
      state.config.transform.normalize.enabled = false;
      state.config.transform.normalize.locale = "default";
      state.config.transform.normalize.strip_accents = false;
    } else if (presetName === "turkish_book") {
      state.config.chunk.depth = 4;
      state.config.chunk.max_size = 384;
      state.config.chunk.overlap = 48;
      state.config.chunk.size_unit = "tokens";
      state.config.metadata.rename_headers = true;
      state.config.transform.code_blocks = "strip";
      state.config.transform.tables = "flatten";
      state.config.transform.links = "flatten";
      state.config.transform.images = "strip";
      state.config.transform.html = "strip";
      state.config.transform.context_template = null;
      state.config.transform.normalize.enabled = true;
      state.config.transform.normalize.locale = "tr";
      state.config.transform.normalize.strip_accents = true;
      state.tocLocale = "tr";
      setSegmentedActive(els.tocLocaleControl, "data-value", "tr");
    } else if (presetName === "raw_code") {
      state.config.chunk.depth = 6;
      state.config.chunk.max_size = 1024;
      state.config.chunk.overlap = 0;
      state.config.chunk.size_unit = "tokens";
      state.config.metadata.rename_headers = false;
      state.config.transform.code_blocks = "keep";
      state.config.transform.tables = "keep";
      state.config.transform.links = "keep";
      state.config.transform.images = "keep";
      state.config.transform.html = "keep";
      state.config.transform.context_template = null;
      state.config.transform.normalize.enabled = false;
    }

    syncControlsFromConfig();
    scheduleChunkPreview(true);
    showToast(`Applied ${presetName.replace("_", " ")} preset`);
  }

  async function exportChunks(format, pretty) {
    if (!state.chunks.length) {
      showToast("No chunks to export");
      return;
    }

    try {
      const resp = await fetch("/api/export", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ chunks: state.chunks, format, pretty }),
      });

      if (!resp.ok) {
        const err = await resp.json().catch(() => ({ error: `Export failed (${resp.status})` }));
        showToast(err.error || "Export failed");
        return;
      }

      const blob = await resp.blob();
      const filename = format === "json" ? "chunks.json" : "chunks.jsonl";
      triggerDownload(blob, filename);
      showToast(`Exported ${filename}`);
    } catch (err) {
      showToast(`Export error: ${err.message || err}`);
    }
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async function runPipeline() {
    if (!state.chunks.length) {
      showPipelineError("Generate at least one chunk before running the pipeline.");
      return;
    }

    const cfg = collectConfigFromControls();
    const payload = {
      chunks: state.chunks,
      embed: cfg.embed,
      embed_api_key: els.embedApiKeyInput.value.trim() || null,
      sink: state.sinkTarget === "none" ? null : cfg.sink,
      qdrant_api_key: els.qdrantApiKeyInput.value.trim() || null,
    };

    els.runPipelineBtn.disabled = true;
    els.runPipelineBtn.textContent = "Running...";
    els.pipelineResultBanner.hidden = true;
    els.pipelineResultJson.hidden = true;

    try {
      const resp = await fetch("/api/pipeline/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();

      if (!resp.ok) {
        showPipelineError(data.error || `Pipeline failed (${resp.status})`);
        return;
      }

      els.pipelineResultBanner.hidden = false;
      els.pipelineResultBanner.className = "banner banner--ok";
      const uploadText = data.upload_report
        ? ` Uploaded ${data.upload_report.uploaded_chunks} chunk(s) to ${data.upload_report.target} (${data.upload_report.destination}).`
        : "";
      els.pipelineResultBanner.textContent = `Embedded ${data.embedded_count} chunk(s) with ${data.embed_report.model} (dim=${data.embed_report.embedding_dim}).${uploadText}`;

      els.pipelineResultJson.textContent = JSON.stringify(data, null, 2);
      els.pipelineResultJson.hidden = false;
    } catch (err) {
      showPipelineError(`Request error: ${err.message || err}`);
    } finally {
      els.runPipelineBtn.disabled = false;
      els.runPipelineBtn.textContent = "Run pipeline";
    }
  }

  function showPipelineError(message) {
    els.pipelineResultBanner.hidden = false;
    els.pipelineResultBanner.className = "banner banner--danger";
    els.pipelineResultBanner.textContent = message;
  }

  function setDrawerOpen(open) {
    els.controlRail.classList.toggle("is-open", open);
    els.drawerBackdrop.hidden = !open;
    els.drawerToggleBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  // Command Palette (⌘K)
  function buildCommands() {
    const sampleCommands = state.samples.map((sample) => ({
      label: `Load sample: ${sample.label}`,
      group: "Sample",
      run: () => loadSampleById(sample.id, { autoLoadToc: Boolean(sample.toc_json) }),
    }));

    return [
      ...sampleCommands,
      { label: "Preset: Clean RAG", group: "Preset", run: () => applyPreset("clean_rag") },
      { label: "Preset: Turkish Book", group: "Preset", run: () => applyPreset("turkish_book") },
      { label: "Preset: Raw Code", group: "Preset", run: () => applyPreset("raw_code") },
      { label: "View: Chunks", group: "View", run: () => setActiveView("chunks") },
      { label: "View: Pages & TOC", group: "View", run: () => setActiveView("pages") },
      { label: "View: Config TOML", group: "View", run: () => setActiveView("toml") },
      { label: "View: Embed & Sink", group: "View", run: () => setActiveView("pipeline") },
      { label: "Export JSONL", group: "Export", run: () => exportChunks("jsonl", false) },
      { label: "Export JSON (pretty)", group: "Export", run: () => exportChunks("json", true) },
      { label: "Copy md2rag.toml", group: "Config", run: () => copyToClipboard(state.tomlConfig, "md2rag.toml") },
      {
        label: "Download md2rag.toml",
        group: "Config",
        run: () => triggerDownload(new Blob([state.tomlConfig], { type: "text/plain;charset=utf-8" }), "md2rag.toml"),
      },
      {
        label: "Copy all chunk IDs",
        group: "Chunks",
        run: () => copyToClipboard(state.chunks.map((c) => c.id).join("\n"), "chunk IDs"),
      },
      {
        label: "Focus Markdown editor",
        group: "Editor",
        run: () => els.markdownInput.focus(),
      },
    ];
  }

  function openCmdk() {
    els.cmdkModal.hidden = false;
    els.cmdkInput.value = "";
    state.cmdkIndex = 0;
    renderCmdkList("");
    els.cmdkInput.focus();
  }

  function closeCmdk() {
    els.cmdkModal.hidden = true;
  }

  function renderCmdkList(query) {
    const q = query.trim().toLowerCase();
    const all = buildCommands();
    state.cmdkFiltered = q
      ? all.filter((cmd) => cmd.label.toLowerCase().includes(q) || cmd.group.toLowerCase().includes(q))
      : all;

    if (state.cmdkIndex >= state.cmdkFiltered.length) {
      state.cmdkIndex = 0;
    }

    els.cmdkList.innerHTML = "";
    if (!state.cmdkFiltered.length) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "No matching commands.";
      els.cmdkList.appendChild(empty);
      return;
    }

    const frag = document.createDocumentFragment();
    state.cmdkFiltered.forEach((cmd, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cmdk-item";
      btn.setAttribute("role", "option");
      const selected = idx === state.cmdkIndex;
      btn.classList.toggle("is-selected", selected);
      btn.setAttribute("aria-selected", selected ? "true" : "false");

      const label = document.createElement("span");
      label.className = "cmdk-item__label";
      label.textContent = cmd.label;

      const group = document.createElement("span");
      group.className = "cmdk-item__group";
      group.textContent = cmd.group;

      btn.appendChild(label);
      btn.appendChild(group);
      btn.addEventListener("click", () => {
        closeCmdk();
        cmd.run();
      });
      frag.appendChild(btn);
    });
    els.cmdkList.appendChild(frag);
  }

  function wireEvents() {
    document.querySelectorAll(".tab[data-view]").forEach((tab) => {
      tab.addEventListener("click", () => setActiveView(tab.getAttribute("data-view")));
    });

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => applyPreset(btn.getAttribute("data-preset")));
    });

    els.depthControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-depth]");
      if (!btn || !state.config) return;
      state.config.chunk.depth = Number(btn.getAttribute("data-depth"));
      setSegmentedActive(els.depthControl, "data-depth", state.config.chunk.depth);
      scheduleChunkPreview(true);
    });

    els.sizeUnitControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-value]");
      if (!btn || !state.config) return;
      state.config.chunk.size_unit = btn.getAttribute("data-value");
      setSegmentedActive(els.sizeUnitControl, "data-value", state.config.chunk.size_unit);
      scheduleChunkPreview(true);
    });

    els.tokenizerControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-value]");
      if (!btn || !state.config) return;
      state.config.chunk.tokenizer = btn.getAttribute("data-value");
      setSegmentedActive(els.tokenizerControl, "data-value", state.config.chunk.tokenizer);
      scheduleChunkPreview(true);
    });

    document.querySelectorAll("[data-policy]").forEach((group) => {
      group.addEventListener("click", (e) => {
        const btn = e.target.closest("[data-value]");
        if (!btn || !state.config) return;
        const policyKey = group.getAttribute("data-policy");
        const val = btn.getAttribute("data-value");
        state.config.transform[policyKey] = val;
        setSegmentedActive(group, "data-value", val);
        scheduleChunkPreview(true);
      });
    });

    els.normLocaleControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-value]");
      if (!btn || !state.config) return;
      state.config.transform.normalize.locale = btn.getAttribute("data-value");
      setSegmentedActive(els.normLocaleControl, "data-value", state.config.transform.normalize.locale);
      scheduleChunkPreview(true);
    });

    els.tocLocaleControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-value]");
      if (!btn) return;
      state.tocLocale = btn.getAttribute("data-value");
      setSegmentedActive(els.tocLocaleControl, "data-value", state.tocLocale);
      scheduleChunkPreview(true);
    });

    els.sinkTargetControl.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-value]");
      if (!btn) return;
      state.sinkTarget = btn.getAttribute("data-value");
      setSegmentedActive(els.sinkTargetControl, "data-value", state.sinkTarget);
      updateSinkVisibility();
      scheduleChunkPreview(true);
    });

    [
      els.maxSizeInput,
      els.overlapInput,
      els.contextTemplateInput,
      els.markdownInput,
      els.sourceNameInput,
      els.tocJsonInput,
      els.auditMaxConsecutiveInput,
    ].forEach((input) => {
      input.addEventListener("input", () => scheduleChunkPreview(false));
    });

    [
      els.renameHeadersInput,
      els.includePreambleInput,
      els.filterEmptyInput,
      els.keepOriginalInput,
      els.normalizeEnabledInput,
      els.stripAccentsInput,
      els.tocOverwriteInput,
      els.tocFallbackInput,
      els.tocSortInput,
      els.qdrantCreateCollectionInput,
      els.sinkUseOriginalInput,
    ].forEach((cb) => {
      cb.addEventListener("change", () => scheduleChunkPreview(true));
    });

    [
      els.embedBaseUrlInput,
      els.embedModelInput,
      els.embedBatchSizeInput,
      els.embedDimensionsInput,
      els.sqlitePathInput,
      els.qdrantUrlInput,
      els.qdrantCollectionInput,
      els.qdrantDistanceSelect,
    ].forEach((input) => {
      input.addEventListener("change", () => scheduleChunkPreview(false));
    });

    els.sampleSelect.addEventListener("change", () => {
      const sample = state.samples.find((s) => s.id === els.sampleSelect.value);
      loadSampleById(els.sampleSelect.value, { autoLoadToc: Boolean(sample && sample.toc_json) });
    });

    els.uploadMdBtn.addEventListener("click", () => els.uploadMdInput.click());
    els.uploadMdInput.addEventListener("change", async () => {
      const file = els.uploadMdInput.files && els.uploadMdInput.files[0];
      if (!file) return;
      els.sourceNameInput.value = file.name;
      els.markdownInput.value = await file.text();
      els.uploadMdInput.value = "";
      scheduleChunkPreview(true);
      showToast(`Loaded ${file.name}`);
    });

    els.clearEditorBtn.addEventListener("click", () => {
      els.markdownInput.value = "";
      scheduleChunkPreview(true);
      els.markdownInput.focus();
    });

    // Drag-and-drop Markdown onto editor
    ["dragenter", "dragover"].forEach((evt) => {
      els.editorDropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.editorDropZone.classList.add("is-dragover");
        els.dropHint.hidden = false;
      });
    });

    ["dragleave", "drop"].forEach((evt) => {
      els.editorDropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        els.editorDropZone.classList.remove("is-dragover");
        els.dropHint.hidden = true;
      });
    });

    els.editorDropZone.addEventListener("drop", async (e) => {
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!file) return;
      els.sourceNameInput.value = file.name;
      els.markdownInput.value = await file.text();
      scheduleChunkPreview(true);
      showToast(`Loaded ${file.name}`);
    });

    // Chunk filter & view mode
    els.chunkFilterInput.addEventListener("input", () => {
      state.filterText = els.chunkFilterInput.value;
      renderChunks();
    });

    els.chunkViewMode.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-mode]");
      if (!btn) return;
      state.chunkMode = btn.getAttribute("data-mode");
      setSegmentedActive(els.chunkViewMode, "data-mode", state.chunkMode);
      renderChunks();
    });

    // Exports & Copy
    els.exportJsonlBtn.addEventListener("click", () => exportChunks("jsonl", false));
    els.exportJsonBtn.addEventListener("click", () => exportChunks("json", true));
    els.copyIdsBtn.addEventListener("click", () => {
      if (!state.chunks.length) {
        showToast("No chunk IDs to copy");
        return;
      }
      copyToClipboard(state.chunks.map((c) => c.id).join("\n"), `${state.chunks.length} chunk IDs`);
    });

    // TOC actions
    els.loadSampleTocBtn.addEventListener("click", () => {
      const turkish = state.samples.find((s) => s.toc_json);
      if (!turkish) return;
      loadSampleById(turkish.id, { autoLoadToc: true });
    });

    els.uploadTocBtn.addEventListener("click", () => els.uploadTocInput.click());
    els.uploadTocInput.addEventListener("change", async () => {
      const file = els.uploadTocInput.files && els.uploadTocInput.files[0];
      if (!file) return;
      els.tocJsonInput.value = await file.text();
      els.uploadTocInput.value = "";
      scheduleChunkPreview(true);
      showToast(`Loaded ${file.name}`);
    });

    els.clearTocBtn.addEventListener("click", () => {
      els.tocJsonInput.value = "";
      scheduleChunkPreview(true);
    });

    els.applyTocBtn.addEventListener("click", () => scheduleChunkPreview(true));

    // TOML actions
    els.copyTomlBtn.addEventListener("click", () => copyToClipboard(state.tomlConfig, "md2rag.toml"));
    els.downloadTomlBtn.addEventListener("click", () => {
      triggerDownload(new Blob([state.tomlConfig], { type: "text/plain;charset=utf-8" }), "md2rag.toml");
      showToast("Downloaded md2rag.toml");
    });

    // Pipeline run
    els.runPipelineBtn.addEventListener("click", runPipeline);

    // Mobile drawer
    els.drawerToggleBtn.addEventListener("click", () => {
      const isOpen = els.controlRail.classList.contains("is-open");
      setDrawerOpen(!isOpen);
    });
    els.drawerCloseBtn.addEventListener("click", () => setDrawerOpen(false));
    els.drawerBackdrop.addEventListener("click", () => setDrawerOpen(false));

    // Command palette events
    els.cmdkBtn.addEventListener("click", openCmdk);
    els.cmdkModal.addEventListener("click", (e) => {
      if (e.target === els.cmdkModal) closeCmdk();
    });
    els.cmdkInput.addEventListener("input", () => {
      state.cmdkIndex = 0;
      renderCmdkList(els.cmdkInput.value);
    });
    els.cmdkInput.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        if (state.cmdkFiltered.length) {
          state.cmdkIndex = (state.cmdkIndex + 1) % state.cmdkFiltered.length;
          renderCmdkList(els.cmdkInput.value);
        }
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        if (state.cmdkFiltered.length) {
          state.cmdkIndex = (state.cmdkIndex - 1 + state.cmdkFiltered.length) % state.cmdkFiltered.length;
          renderCmdkList(els.cmdkInput.value);
        }
      } else if (e.key === "Enter") {
        e.preventDefault();
        const chosen = state.cmdkFiltered[state.cmdkIndex];
        if (chosen) {
          closeCmdk();
          chosen.run();
        }
      } else if (e.key === "Escape") {
        e.preventDefault();
        closeCmdk();
      }
    });

    document.addEventListener("keydown", (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (els.cmdkModal.hidden) {
          openCmdk();
        } else {
          closeCmdk();
        }
      } else if (e.key === "Escape") {
        if (!els.cmdkModal.hidden) {
          closeCmdk();
        } else if (els.controlRail.classList.contains("is-open")) {
          setDrawerOpen(false);
        }
      }
    });
  }

  async function init() {
    wireEvents();
    try {
      const resp = await fetch("/api/defaults");
      if (!resp.ok) {
        throw new Error(`Failed to load defaults (${resp.status})`);
      }
      const data = await resp.json();
      state.config = data.config;
      state.samples = data.samples || [];
      state.tomlConfig = data.toml || "";
      els.versionTag.textContent = `v${data.version}`;

      els.sampleSelect.innerHTML = "";
      state.samples.forEach((sample) => {
        const opt = document.createElement("option");
        opt.value = sample.id;
        opt.textContent = sample.label;
        els.sampleSelect.appendChild(opt);
      });

      syncControlsFromConfig();
      setSegmentedActive(els.tocLocaleControl, "data-value", state.tocLocale);
      renderToml();

      if (state.samples.length) {
        await loadSampleById(state.samples[0].id, { autoLoadToc: false, silent: true });
      }
    } catch (err) {
      showValidationError(`Workbench initialization failed: ${err.message || err}`);
    }
  }

  init();
})();
