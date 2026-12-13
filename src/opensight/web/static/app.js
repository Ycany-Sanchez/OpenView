/* ==========================================================================
   OpenSight Frontend Controller — Sculptural Depth & Daylight Workbench
   Lenis + GSAP ScrollTrigger 3-Plane Parallax + Expanding Portal + Split Shutter
   ========================================================================== */

let LenisLib = null;
let gsap = null;
let ScrollTrigger = null;

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const isCoarsePointer = window.matchMedia("(pointer: coarse)").matches;

const LAYER_INFO = {
  green_clahe: {
    title: "Green Channel + CLAHE",
    short: "Green CLAHE",
    desc: "Extracts the hemoglobin-sensitive green channel and applies contrast-limited adaptive histogram equalization inside the retinal mask so vessels and dark micro-spots stand out cleanly.",
  },
  normalized: {
    title: "Illumination Normalized",
    short: "Illumination Norm",
    desc: "Subtracts a resolution-scaled Gaussian lighting estimate and equalizes LAB lightness so uneven flash falloff across different fundus cameras is flattened.",
  },
  candidate_overlay: {
    title: "Candidate Regions (CV)",
    short: "Candidate Regions",
    desc: "Highlights unvalidated computer-vision dark-spot (cyan) and bright-patch (gold) candidate blobs inside the rim-eroded retinal interior. Candidate blobs are never confirmed clinical lesions.",
  },
};

const appState = {
  activeView: "overview",
  status: null,
  heroSpecimen: null,
  activePortalLayer: "green_clahe",
  shutterPct: 52,
  samples: [],
  revealLabels: false,
  selectedImageId: null,
  currentAnalysis: null,
  activeStageKey: "original",
  evaluation: null,
  simulatedEval: null,
  evalSubset: "assessed",
  simThreshold: 0.5,
  simHalfWidth: 0.15,
  lenis: null,
  gsapCtx: null,
};

async function loadMotionLibraries() {
  if (reducedMotion) return;
  try {
    const [lenisMod, gsapMod, stMod] = await Promise.all([
      import("https://cdn.jsdelivr.net/npm/lenis@1/+esm"),
      import("https://cdn.jsdelivr.net/npm/gsap@3/+esm"),
      import("https://cdn.jsdelivr.net/npm/gsap@3/ScrollTrigger/+esm"),
    ]);
    LenisLib = lenisMod.default;
    gsap = gsapMod.default;
    ScrollTrigger = stMod.ScrollTrigger;
    gsap.registerPlugin(ScrollTrigger);
  } catch (_err) {
    LenisLib = null;
    gsap = null;
  }
}

async function fetchJson(url) {
  const resp = await fetch(url);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `Request failed (${resp.status})`);
  }
  return data;
}

/* ==========================================================================
   Theme 2 Motion Choreography: 3-Plane Parallax + Expanding Portal + Finale
   ========================================================================== */

function initChoreography() {
  if (reducedMotion || !gsap) return;

  if (LenisLib && !appState.lenis) {
    const lenis = new LenisLib({ lerp: 0.09, smoothWheel: true });
    if (ScrollTrigger) lenis.on("scroll", ScrollTrigger.update);
    gsap.ticker.add((time) => lenis.raf(time * 1000));
    gsap.ticker.lagSmoothing(0);
    appState.lenis = lenis;
  }

  if (appState.gsapCtx) {
    appState.gsapCtx.revert();
  }

  appState.gsapCtx = gsap.context(() => {
    const cleanups = [];

    // Crisp entrance for 3-plane hero
    gsap.from("[data-depth='type']", {
      yPercent: 16,
      opacity: 0,
      duration: 0.9,
      ease: "power3.out",
      clearProps: "opacity",
    });

    gsap.from("[data-depth='fg']", {
      yPercent: 10,
      scale: 0.94,
      opacity: 0,
      duration: 1.0,
      delay: 0.08,
      ease: "power3.out",
      clearProps: "opacity",
    });

    gsap.from("[data-hero-reveal]", {
      y: 22,
      opacity: 0,
      duration: 0.8,
      delay: 0.18,
      ease: "power3.out",
      clearProps: "transform,opacity",
    });

    // Subtle weighted optical pointer tilt on the foreground lens sculpture (desktop only)
    const sculptureImg = document.getElementById("hero-sculpture-img");
    const heroEl = document.querySelector("[data-hero]");
    if (sculptureImg && heroEl && !isCoarsePointer) {
      const xTo = gsap.quickTo(sculptureImg, "x", { duration: 0.5, ease: "power3.out" });
      const yTo = gsap.quickTo(sculptureImg, "y", { duration: 0.5, ease: "power3.out" });
      const rTo = gsap.quickTo(sculptureImg, "rotation", { duration: 0.6, ease: "power3.out" });

      const onMove = (ev) => {
        const rect = heroEl.getBoundingClientRect();
        const nx = (ev.clientX - rect.left) / Math.max(rect.width, 1) - 0.5;
        const ny = (ev.clientY - rect.top) / Math.max(rect.height, 1) - 0.5;
        xTo(nx * 24);
        yTo(ny * 16);
        rTo(-7 + nx * 4.5);
      };
      const onLeave = () => {
        xTo(0);
        yTo(0);
        rTo(-7);
      };
      heroEl.addEventListener("pointermove", onMove);
      heroEl.addEventListener("pointerleave", onLeave);
      cleanups.push(() => {
        heroEl.removeEventListener("pointermove", onMove);
        heroEl.removeEventListener("pointerleave", onLeave);
      });
    }

    if (ScrollTrigger) {
      // Multi-plane foreground-over-type scroll parallax sandwich
      gsap.to("[data-depth='fg']", {
        yPercent: -16,
        ease: "none",
        scrollTrigger: {
          trigger: "[data-hero]",
          start: "top top",
          end: "bottom top",
          scrub: true,
        },
      });

      gsap.to("[data-depth='type']", {
        yPercent: 20,
        ease: "none",
        scrollTrigger: {
          trigger: "[data-hero]",
          start: "top top",
          end: "bottom top",
          scrub: true,
        },
      });

      // Theme 2 Scroll-Expanding Architectural Optical Portal
      const portal = document.getElementById("optical-portal");
      if (portal && window.innerWidth > 720) {
        gsap.fromTo(
          portal,
          { clipPath: "inset(0% 8% 0% 8% round 26px)" },
          {
            clipPath: "inset(0% 0% 0% 0% round 12px)",
            ease: "none",
            scrollTrigger: {
              trigger: "#chapter-portal",
              start: "top 82%",
              end: "top 24%",
              scrub: 0.6,
            },
          }
        );
      }

      // Section editorial reveals
      document.querySelectorAll("[data-scroll-reveal]").forEach((el) => {
        gsap.from(el, {
          y: 28,
          opacity: 0,
          duration: 0.78,
          ease: "power3.out",
          clearProps: "transform,opacity",
          scrollTrigger: {
            trigger: el,
            start: "top 85%",
            once: true,
          },
        });
      });

      // Signature Theme 2 rising monumental wordmark in pitch-carbon footer
      const footerWord = document.getElementById("footer-monumental");
      if (footerWord) {
        gsap.from(footerWord, {
          yPercent: 58,
          duration: 0.9,
          ease: "power4.out",
          clearProps: "transform",
          scrollTrigger: {
            trigger: ".carbon-footer",
            start: "top 88%",
            once: true,
          },
        });
      }
    }

    return () => cleanups.forEach((fn) => fn());
  });
}

/* ==========================================================================
   Interactive OpenCV Optical Split Shutter (Portal Specimen Inspector)
   ========================================================================== */

function initSplitShutter() {
  const stage = document.getElementById("shutter-stage");
  const revealWrap = document.getElementById("shutter-reveal-wrap");
  const divider = document.getElementById("shutter-divider");
  if (!stage || !revealWrap || !divider) return;

  const setShutter = (pct) => {
    const clamped = Math.max(10, Math.min(90, pct));
    appState.shutterPct = clamped;
    revealWrap.style.clipPath = `inset(0 0 0 ${clamped}%)`;
    divider.style.left = `${clamped}%`;
    stage.setAttribute("aria-valuenow", String(Math.round(clamped)));
  };

  let dragging = false;
  const updateFromClientX = (clientX) => {
    const rect = stage.getBoundingClientRect();
    const pct = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
    setShutter(pct);
  };

  stage.addEventListener("pointerdown", (ev) => {
    dragging = true;
    stage.setPointerCapture(ev.pointerId);
    updateFromClientX(ev.clientX);
  });
  stage.addEventListener("pointermove", (ev) => {
    if (!dragging) return;
    updateFromClientX(ev.clientX);
  });
  stage.addEventListener("pointerup", () => {
    dragging = false;
  });
  stage.addEventListener("pointercancel", () => {
    dragging = false;
  });

  stage.addEventListener("keydown", (ev) => {
    if (ev.key === "ArrowLeft") {
      ev.preventDefault();
      setShutter(appState.shutterPct - 5);
    } else if (ev.key === "ArrowRight") {
      ev.preventDefault();
      setShutter(appState.shutterPct + 5);
    }
  });

  const selectChannel = (layerKey) => {
    appState.activePortalLayer = layerKey;
    document.querySelectorAll(".channel-btn").forEach((btn) => {
      const active = btn.dataset.layer === layerKey;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
    });

    const meta = LAYER_INFO[layerKey] || LAYER_INFO.green_clahe;
    const rightLbl = document.getElementById("shutter-right-label");
    const titleEl = document.getElementById("portal-layer-title");
    const descEl = document.getElementById("portal-layer-desc");
    if (rightLbl) rightLbl.textContent = meta.short;
    if (titleEl) titleEl.textContent = meta.title;
    if (descEl) descEl.textContent = meta.desc;

    const layerImg = document.getElementById("shutter-layer-img");
    if (layerImg && appState.heroSpecimen && appState.heroSpecimen.layers[layerKey]) {
      layerImg.src = appState.heroSpecimen.layers[layerKey];
      layerImg.classList.add("is-loaded");
    }
  };

  document.querySelectorAll(".channel-btn").forEach((btn) => {
    btn.addEventListener("click", () => selectChannel(btn.dataset.layer));
  });

  setShutter(52);
  return { selectChannel };
}

/* ==========================================================================
   View Switching (Overview / Sample Inspector / Evaluation)
   ========================================================================== */

function switchView(viewName) {
  appState.activeView = viewName;
  document.querySelectorAll(".app-view").forEach((sec) => {
    const isTarget = sec.id === `view-${viewName}`;
    sec.hidden = !isTarget;
    sec.classList.toggle("is-active", isTarget);
  });

  document.querySelectorAll(".nav-link").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
  });

  if (appState.lenis) {
    appState.lenis.scrollTo(0, { immediate: true });
  } else {
    window.scrollTo({ top: 0, behavior: "auto" });
  }

  if (viewName === "inspector" && appState.samples.length === 0) {
    loadSamplesCatalog();
  }
  if (viewName === "evaluation" && !appState.evaluation) {
    loadEvaluationView();
  }
  if (viewName === "overview" && ScrollTrigger) {
    setTimeout(() => ScrollTrigger.refresh(), 80);
  }
}

/* ==========================================================================
   Hydrate System Status & Live Specimen Data
   ========================================================================== */

async function loadInitialStatus(shutterController) {
  try {
    const [status, specimen] = await Promise.all([
      fetchJson("/api/status"),
      fetchJson("/api/hero-specimen"),
    ]);
    appState.status = status;
    appState.heroSpecimen = specimen;

    const setTxt = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };

    setTxt("global-safety-text", status.project.research_notice);

    const modeTag = document.getElementById("dataset-mode-tag");
    if (modeTag) {
      modeTag.textContent = status.dataset.is_synthetic
        ? "Synthetic Demo Mode"
        : status.dataset.display_name;
      modeTag.classList.toggle("is-synthetic", Boolean(status.dataset.is_synthetic));
    }

    const kind = status.dataset.is_synthetic ? "Synthetic demo" : "Public dataset";
    setTxt("hero-dataset-summary", `${kind}: ${status.dataset.total_images} fundus images`);

    if (status.splits) {
      setTxt(
        "hero-split-summary",
        status.splits.patient_grouping_used
          ? `Patient-grouped splits (${status.splits.patient_overlap_count} overlap)`
          : "Stratified image-level split (no patient IDs)"
      );
    }

    const qt = status.quality_thresholds;
    setTxt("gate-focus-thresh", `>= ${qt.min_laplacian_var.toFixed(1)}`);
    setTxt("gate-exposure-thresh", `${qt.min_brightness.toFixed(0)}-${qt.max_brightness.toFixed(0)}`);
    setTxt("gate-framing-thresh", `>= ${(qt.min_fov_area_ratio * 100).toFixed(0)}%`);

    const uLow = status.modeling.uncertainty_low.toFixed(2);
    const uHigh = status.modeling.uncertainty_high.toFixed(2);
    setTxt("landing-u-low", uLow);
    setTxt("landing-u-high", uHigh);
    setTxt("landing-u-band", `${uLow} to ${uHigh}`);
    setTxt("scope-dataset-name", status.dataset.is_synthetic ? "Synthetic Demo" : status.dataset.mode);
    setTxt(
      "scope-quality-ratio",
      `${status.dataset.quality_passed_images} / ${status.dataset.total_images} passed`
    );
    setTxt(
      "scope-patient-overlap",
      status.splits ? String(status.splits.patient_overlap_count) : "N/A"
    );

    // Populate optical portal specimen & metrics
    const tag = specimen.is_synthetic ? "Synthetic specimen" : "Dataset specimen";
    setTxt(
      "hero-specimen-label",
      `${tag}: ${specimen.image_id} (${specimen.split || "dataset"} split, ICDR grade ${specimen.raw_grade})`
    );
    setTxt("portal-quality-score", `${specimen.quality_score.toFixed(0)}/100`);
    setTxt("portal-focus-var", specimen.laplacian_variance.toFixed(1));
    setTxt("portal-fov-cov", `${specimen.fov_coverage_pct.toFixed(1)}%`);

    const baseImg = document.getElementById("shutter-base-img");
    if (baseImg && specimen.layers.cropped) {
      baseImg.src = specimen.layers.cropped;
      baseImg.classList.add("is-loaded");
    }
    if (shutterController) {
      shutterController.selectChannel(appState.activePortalLayer);
    }
  } catch (err) {
    const modeTag = document.getElementById("dataset-mode-tag");
    if (modeTag) modeTag.textContent = "Setup required";
    const lbl = document.getElementById("hero-specimen-label");
    if (lbl) lbl.textContent = err.message;
  }
}

/* ==========================================================================
   VIEW 2: SAMPLE INSPECTOR LOGIC
   ========================================================================== */

async function loadSamplesCatalog() {
  const errBox = document.getElementById("inspector-error");
  if (errBox) errBox.hidden = true;

  const params = new URLSearchParams();
  const split = document.getElementById("filter-split")?.value;
  const quality = document.getElementById("filter-quality")?.value;
  const label = document.getElementById("filter-label")?.value;
  const search = document.getElementById("sample-search")?.value?.trim();

  if (split && split !== "all") params.set("split", split);
  if (quality && quality !== "all") params.set("quality", quality);
  if (label && label !== "all") params.set("label", label);
  if (search) params.set("search", search);

  try {
    const data = await fetchJson(`/api/samples?${params.toString()}`);
    appState.samples = data.samples;
    renderSampleList(data.samples);

    const countEl = document.getElementById("catalog-count");
    if (countEl) countEl.textContent = `${data.filtered_count} of ${data.total}`;

    if (data.samples.length > 0) {
      const stillVisible = data.samples.some((s) => s.image_id === appState.selectedImageId);
      if (!stillVisible) {
        await inspectSample(data.samples[0].image_id);
      }
    } else {
      renderEmptyInspectorState();
    }
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    }
  }
}

function renderEmptyInspectorState() {
  appState.selectedImageId = null;
  appState.currentAnalysis = null;
  const panel = document.getElementById("outcome-panel");
  if (panel) panel.classList.remove("is-deferred", "is-higher", "is-lower");
  document.getElementById("sample-meta-line").textContent = "No matching dataset samples";
  document.getElementById("outcome-heading").textContent = "Adjust filters to inspect a sample";
  document.getElementById("outcome-score").textContent = "--";
  document.getElementById("outcome-explanation").textContent =
    "No configured dataset images match your current search or filter settings.";
  document.getElementById("outcome-safety-note").textContent = "";
  const marker = document.getElementById("gauge-marker");
  if (marker) marker.hidden = true;
  const exportSampleLink = document.getElementById("export-sample-json");
  if (exportSampleLink) {
    exportSampleLink.href = "#";
    exportSampleLink.setAttribute("aria-disabled", "true");
  }
  const primaryImg = document.getElementById("primary-stage-img");
  if (primaryImg) primaryImg.removeAttribute("src");
  document.getElementById("active-stage-caption").textContent =
    "Select a sample from the sidebar to inspect OpenCV stages.";
  document.getElementById("stage-strip").innerHTML = "";
  document.getElementById("quality-checks-list").innerHTML = "";
  document.getElementById("feature-highlights-list").innerHTML = "";
  document.getElementById("overall-quality-score").textContent = "--";
  document.getElementById("candidate-summary").textContent = "--";
}

function renderSampleList(samples) {
  const listEl = document.getElementById("sample-list");
  if (!listEl) return;
  listEl.innerHTML = "";

  if (samples.length === 0) {
    const empty = document.createElement("p");
    empty.className = "plate-caption";
    empty.textContent = "No dataset images match the current filter.";
    listEl.appendChild(empty);
    return;
  }

  samples.forEach((item) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "sample-item";
    if (item.image_id === appState.selectedImageId) btn.classList.add("is-selected");
    btn.setAttribute("role", "option");
    btn.setAttribute("aria-selected", item.image_id === appState.selectedImageId ? "true" : "false");

    const img = document.createElement("img");
    img.className = "sample-thumb";
    img.src = item.thumbnail_url;
    img.alt = `Fundus thumbnail ${item.image_id}`;
    img.loading = "lazy";

    const info = document.createElement("div");
    const title = document.createElement("span");
    title.className = "sample-item-title";
    title.textContent = item.image_id;

    const sub = document.createElement("div");
    sub.className = "sample-item-sub";

    const splitTag = document.createElement("span");
    splitTag.textContent = appState.revealLabels
      ? `${item.split || "data"} / G${item.raw_grade}`
      : `${item.split || "data"}`;
    sub.appendChild(splitTag);

    const qTag = document.createElement("span");
    qTag.className = `status-tag ${item.quality_passed ? "is-pass" : "is-fail"}`;
    qTag.textContent = item.quality_passed ? "Pass" : item.synthetic_degradation || "Flagged";
    sub.appendChild(qTag);

    if (item.cached_status === "unable_to_assess" && item.quality_passed) {
      const uTag = document.createElement("span");
      uTag.className = "status-tag is-fail";
      uTag.textContent = "Uncertain";
      sub.appendChild(uTag);
    }

    info.appendChild(title);
    info.appendChild(sub);
    btn.appendChild(img);
    btn.appendChild(info);

    btn.addEventListener("click", () => inspectSample(item.image_id));
    listEl.appendChild(btn);
  });
}

async function inspectSample(imageId) {
  appState.selectedImageId = imageId;
  const errBox = document.getElementById("inspector-error");
  if (errBox) errBox.hidden = true;

  document.querySelectorAll(".sample-item").forEach((el) => {
    const title = el.querySelector(".sample-item-title")?.textContent;
    const isMatch = title === imageId;
    el.classList.toggle("is-selected", isMatch);
    el.setAttribute("aria-selected", isMatch ? "true" : "false");
  });

  try {
    const data = await fetchJson(`/api/analyze/${encodeURIComponent(imageId)}`);
    appState.currentAnalysis = data;
    renderAnalysisResult(data);
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    }
  }
}

function renderAnalysisResult(data) {
  const panel = document.getElementById("outcome-panel");
  if (panel) {
    panel.classList.remove("is-deferred", "is-higher", "is-lower");
    if (data.status === "unable_to_assess") panel.classList.add("is-deferred");
    else if (data.research_signal === "higher_research_signal") panel.classList.add("is-higher");
    else panel.classList.add("is-lower");
  }

  const s = data.sample || {};
  const labelMeta =
    s.raw_grade !== undefined
      ? appState.revealLabels
        ? `Grade ${s.raw_grade} (${s.binary_label === 1 ? "Referable DR" : "Non-Referable"})`
        : "Dataset label hidden (Blind Review)"
      : null;
  const metaParts = [
    s.image_id || "Image",
    s.is_synthetic ? "Synthetic Demo" : "Dataset Image",
    s.split ? `Split: ${s.split}` : null,
    s.patient_id ? `Patient: ${s.patient_id}` : null,
    labelMeta,
  ].filter(Boolean);

  document.getElementById("sample-meta-line").textContent = metaParts.join("  |  ");
  const exportSampleLink = document.getElementById("export-sample-json");
  if (exportSampleLink && s.image_id) {
    exportSampleLink.href = `/api/export/sample/${encodeURIComponent(s.image_id)}.json`;
    exportSampleLink.removeAttribute("aria-disabled");
  }
  document.getElementById("outcome-heading").textContent = data.outcome_label;
  document.getElementById("outcome-score").textContent =
    data.research_score === null ? "N/A" : data.research_score.toFixed(2);
  document.getElementById("outcome-explanation").textContent = data.explanation;
  document.getElementById("outcome-safety-note").textContent = data.research_disclaimer;

  const uLow = data.uncertainty_band.low;
  const uHigh = data.uncertainty_band.high;
  const thr = data.decision_threshold;
  const zoneEl = document.getElementById("gauge-uncertainty-zone");
  if (zoneEl) {
    zoneEl.style.left = `${uLow * 100}%`;
    zoneEl.style.width = `${(uHigh - uLow) * 100}%`;
  }
  const lowTick = document.getElementById("gauge-low-label");
  const thrTick = document.getElementById("gauge-thr-label");
  const highTick = document.getElementById("gauge-high-label");
  if (lowTick) {
    lowTick.textContent = uLow.toFixed(2);
    lowTick.style.left = `${uLow * 100}%`;
  }
  if (thrTick) {
    thrTick.textContent = thr.toFixed(2);
    thrTick.style.left = `${thr * 100}%`;
  }
  if (highTick) {
    highTick.textContent = uHigh.toFixed(2);
    highTick.style.left = `${uHigh * 100}%`;
  }

  const marker = document.getElementById("gauge-marker");
  if (marker) {
    if (data.research_score === null) {
      marker.hidden = true;
    } else {
      marker.hidden = false;
      marker.style.left = `${Math.max(1, Math.min(99, data.research_score * 100))}%`;
    }
  }

  const strip = document.getElementById("stage-strip");
  strip.innerHTML = "";
  const availableKeys = data.stages.map((st) => st.key);
  if (!availableKeys.includes(appState.activeStageKey)) {
    appState.activeStageKey = availableKeys[0] || "original";
  }

  data.stages.forEach((stage) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "stage-thumb-btn";
    if (stage.key === appState.activeStageKey) btn.classList.add("is-active");
    btn.setAttribute("role", "tab");
    btn.setAttribute("aria-selected", stage.key === appState.activeStageKey ? "true" : "false");

    const im = document.createElement("img");
    im.src = stage.image_uri;
    im.alt = stage.title;
    const lbl = document.createElement("span");
    lbl.textContent = stage.title;

    btn.appendChild(im);
    btn.appendChild(lbl);
    btn.addEventListener("click", () => selectPreprocessingStage(stage.key));
    strip.appendChild(btn);
  });

  selectPreprocessingStage(appState.activeStageKey);

  const overallBadge = document.getElementById("overall-quality-score");
  overallBadge.textContent = data.quality.passed
    ? `Passed (${data.quality.overall_score.toFixed(0)}/100)`
    : `Flagged (${data.quality.overall_score.toFixed(0)}/100)`;
  overallBadge.className = `state-pill tabular-num ${data.quality.passed ? "is-pass" : "is-fail"}`;

  const qList = document.getElementById("quality-checks-list");
  qList.innerHTML = "";
  data.quality.checks.forEach((chk) => {
    const row = document.createElement("div");
    row.className = "quality-check-row";

    const top = document.createElement("div");
    top.className = "check-top";
    const nameEl = document.createElement("strong");
    nameEl.textContent = `${chk.label} (${chk.passed ? "Pass" : "Flagged"})`;
    const valEl = document.createElement("span");
    valEl.className = "check-metric-val tabular-num";
    valEl.textContent = `${chk.value.toFixed(1)} ${chk.unit} (target ${chk.threshold_summary})`;
    top.appendChild(nameEl);
    top.appendChild(valEl);

    const track = document.createElement("div");
    track.className = "progress-track";
    const fill = document.createElement("div");
    fill.className = `progress-fill ${chk.passed ? "" : "is-fail"}`;
    fill.style.width = `${Math.max(4, Math.min(100, chk.score))}%`;
    track.appendChild(fill);

    const detail = document.createElement("p");
    detail.className = "check-detail";
    detail.textContent = chk.failure_reason || chk.detail;

    row.appendChild(top);
    row.appendChild(track);
    row.appendChild(detail);
    qList.appendChild(row);
  });

  const candEl = document.getElementById("candidate-summary");
  candEl.textContent = `${data.candidate_counts.dark_candidates} dark / ${data.candidate_counts.bright_candidates} bright`;

  const fList = document.getElementById("feature-highlights-list");
  fList.innerHTML = "";
  if (!data.feature_highlights || data.feature_highlights.length === 0) {
    const msg = document.createElement("p");
    msg.className = "plate-caption";
    msg.textContent =
      "Model feature scoring was skipped because the image did not pass the OpenCV quality gate.";
    fList.appendChild(msg);
  } else {
    data.feature_highlights.forEach((feat) => {
      const row = document.createElement("div");
      row.className = "feature-row";

      const left = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = feat.description;
      const small = document.createElement("small");
      small.textContent = `${feat.name} (importance ${(feat.importance * 100).toFixed(1)}%)`;
      left.appendChild(title);
      left.appendChild(small);

      const right = document.createElement("div");
      right.className = "feature-numbers tabular-num";
      const sign = feat.z_score >= 0 ? "+" : "";
      const valStrong = document.createElement("strong");
      valStrong.textContent = feat.value.toFixed(3);
      const sdSpan = document.createElement("span");
      sdSpan.textContent = `${sign}${feat.z_score.toFixed(1)} SD`;
      right.appendChild(valStrong);
      right.appendChild(document.createElement("br"));
      right.appendChild(sdSpan);

      row.appendChild(left);
      row.appendChild(right);
      fList.appendChild(row);
    });
  }
}

function selectPreprocessingStage(stageKey) {
  if (!appState.currentAnalysis) return;
  appState.activeStageKey = stageKey;
  const stage = appState.currentAnalysis.stages.find((st) => st.key === stageKey);
  if (!stage) return;

  const img = document.getElementById("primary-stage-img");
  const cap = document.getElementById("active-stage-caption");
  if (img) img.src = stage.image_uri;
  if (cap) cap.textContent = `${stage.title}: ${stage.caption}`;

  document.querySelectorAll(".stage-thumb-btn").forEach((btn, idx) => {
    const item = appState.currentAnalysis.stages[idx];
    const active = item && item.key === stageKey;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
}

function initInspectorLoupe() {
  const frame = document.getElementById("primary-stage-frame");
  const img = document.getElementById("primary-stage-img");
  const loupe = document.getElementById("inspector-loupe");
  const toggle = document.getElementById("inspector-loupe-toggle");
  if (!frame || !img || !loupe || isCoarsePointer) return;

  const ZOOM = 2.2;
  frame.addEventListener("pointermove", (ev) => {
    if (!toggle?.checked || !img.src) {
      loupe.style.opacity = "0";
      return;
    }
    const imgRect = img.getBoundingClientRect();
    const frameRect = frame.getBoundingClientRect();
    if (
      ev.clientX < imgRect.left ||
      ev.clientX > imgRect.right ||
      ev.clientY < imgRect.top ||
      ev.clientY > imgRect.bottom
    ) {
      loupe.style.opacity = "0";
      return;
    }
    const relX = ev.clientX - imgRect.left;
    const relY = ev.clientY - imgRect.top;
    const half = loupe.offsetWidth / 2;

    loupe.style.opacity = "1";
    loupe.style.left = `${ev.clientX - frameRect.left - half}px`;
    loupe.style.top = `${ev.clientY - frameRect.top - half}px`;
    loupe.style.backgroundImage = `url("${img.src}")`;
    loupe.style.backgroundSize = `${imgRect.width * ZOOM}px ${imgRect.height * ZOOM}px`;
    loupe.style.backgroundPosition = `${-(relX * ZOOM - half)}px ${-(relY * ZOOM - half)}px`;
  });

  frame.addEventListener("pointerleave", () => {
    loupe.style.opacity = "0";
  });
}

/* ==========================================================================
   VIEW 3: EVALUATION REPORT LOGIC
   ========================================================================== */

async function loadEvaluationView() {
  const errBox = document.getElementById("eval-error");
  if (errBox) errBox.hidden = true;

  try {
    const report = await fetchJson("/api/evaluation");
    appState.evaluation = report;
    appState.simulatedEval = null;

    const pol = report.decision_policy;
    appState.simThreshold = Number(pol.decision_threshold);
    appState.simHalfWidth = Number(((pol.uncertainty_high - pol.uncertainty_low) / 2).toFixed(2));
    syncPolicySliders();
    renderEvaluationReport();
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    }
  }
}

function getActivePolicyBounds() {
  const thr = appState.simThreshold;
  const hw = appState.simHalfWidth;
  const low = Math.max(0, Number((thr - hw).toFixed(2)));
  const high = Math.min(1, Number((thr + hw).toFixed(2)));
  return { threshold: Number(thr.toFixed(2)), low, high, halfWidth: Number(hw.toFixed(2)) };
}

function syncPolicySliders() {
  const { threshold, low, high, halfWidth } = getActivePolicyBounds();
  const thrSlider = document.getElementById("slider-threshold");
  const uncSlider = document.getElementById("slider-uncertainty");
  const thrVal = document.getElementById("slider-threshold-val");
  const uncVal = document.getElementById("slider-uncertainty-val");
  if (thrSlider) thrSlider.value = String(threshold);
  if (uncSlider) uncSlider.value = String(halfWidth);
  if (thrVal) thrVal.textContent = threshold.toFixed(2);
  if (uncVal) {
    uncVal.textContent =
      halfWidth <= 0.001
        ? "Disabled (0.00)"
        : `${low.toFixed(2)} to ${high.toFixed(2)} (+/-${halfWidth.toFixed(2)})`;
  }

  const csvLink = document.getElementById("export-eval-csv");
  if (csvLink) {
    const qs = new URLSearchParams({
      threshold: threshold.toFixed(2),
      uncertainty_low: low.toFixed(2),
      uncertainty_high: high.toFixed(2),
    });
    csvLink.href = `/api/export/evaluation.csv?${qs.toString()}`;
  }
}

async function runThresholdSimulation() {
  if (!appState.evaluation) return;
  syncPolicySliders();
  const { threshold, low, high } = getActivePolicyBounds();
  try {
    const resp = await fetch("/api/evaluation/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision_threshold: threshold,
        uncertainty_low: low,
        uncertainty_high: high,
      }),
    });
    if (!resp.ok) return;
    appState.simulatedEval = await resp.json();
    renderEvaluationReport();
  } catch (_err) {
    // Keep last rendered state intact on transient error
  }
}

function fmtPct(val) {
  return val === null || val === undefined ? "N/A" : `${(val * 100).toFixed(1)}%`;
}

function renderEvaluationReport() {
  const report = appState.evaluation;
  if (!report) return;
  const active = appState.simulatedEval || report;

  document.getElementById("eval-clinical-notice").textContent = report.clinical_limitation_notice;
  const ds = report.dataset;
  document.getElementById("eval-dataset-subtitle").textContent =
    `${ds.display_name} (${report.split_name} split, label: ${ds.target_label_display})`;

  const metrics =
    appState.evalSubset === "assessed"
      ? active.assessed_metrics
      : active.all_quality_passing_metrics;
  const def = active.deferral_summary;

  document.getElementById("metric-sensitivity").textContent = fmtPct(metrics.sensitivity);
  document.getElementById("metric-specificity").textContent = fmtPct(metrics.specificity);
  document.getElementById("metric-roc-auc").textContent =
    metrics.roc_auc === null ? "N/A" : metrics.roc_auc.toFixed(3);
  document.getElementById("metric-roc-note").textContent =
    metrics.roc_auc_note || "Receiver operating characteristic area under curve";
  document.getElementById("metric-coverage").textContent = fmtPct(def.coverage_rate);
  document.getElementById("metric-coverage-note").textContent =
    `${def.assessed_count} assessed of ${def.total_samples} held-out test images`;

  const cm = metrics.confusion_matrix;
  document.getElementById("cm-sample-count").textContent = `n = ${metrics.n_samples}`;
  document.getElementById("cm-tn").textContent = String(cm.tn);
  document.getElementById("cm-fp").textContent = String(cm.fp);
  document.getElementById("cm-fn").textContent = String(cm.fn);
  document.getElementById("cm-tp").textContent = String(cm.tp);

  const secRow = document.getElementById("secondary-metrics-row");
  secRow.replaceChildren();
  [
    ["Precision (PPV): ", fmtPct(metrics.precision)],
    ["NPV: ", fmtPct(metrics.npv)],
    ["F1 Score: ", fmtPct(metrics.f1_score)],
    ["Accuracy: ", fmtPct(metrics.accuracy)],
  ].forEach(([lbl, val]) => {
    const sp = document.createElement("span");
    sp.appendChild(document.createTextNode(lbl));
    const st = document.createElement("strong");
    st.textContent = val;
    sp.appendChild(st);
    secRow.appendChild(sp);
  });

  const opPoint = active.operating_point
    ? active.operating_point[appState.evalSubset]
    : {
        tpr: metrics.sensitivity,
        fpr: metrics.specificity !== null ? Number((1 - metrics.specificity).toFixed(4)) : null,
        threshold: appState.simThreshold,
      };

  renderRocSvg(metrics.roc_curve, metrics.roc_auc, opPoint);
  renderDeferralAndSplits({ ...report, deferral_summary: def });
  renderImportanceBars(report.top_features || []);
  renderEvalSamplesTable(active.samples || report.samples || []);
}

function renderRocSvg(points, auc, operatingPoint = null) {
  const wrap = document.getElementById("roc-svg-wrap");
  const readout = document.getElementById("roc-hover-readout");
  if (!wrap) return;

  if (!points || points.length < 2) {
    wrap.innerHTML = `<p class="plate-caption">ROC curve requires both positive and negative samples in the selected subset.</p>`;
    return;
  }

  const W = 440;
  const H = 300;
  const pad = { top: 18, right: 20, bottom: 42, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const toX = (fpr) => pad.left + fpr * plotW;
  const toY = (tpr) => pad.top + (1 - tpr) * plotH;

  const linePath = points
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${toX(pt.fpr).toFixed(2)} ${toY(pt.tpr).toFixed(2)}`)
    .join(" ");
  const areaPath = `${linePath} L ${toX(1).toFixed(2)} ${toY(0).toFixed(2)} L ${toX(0).toFixed(2)} ${toY(0).toFixed(2)} Z`;

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map((v) => {
      const gx = toX(v).toFixed(1);
      const gy = toY(v).toFixed(1);
      return `
        <line x1="${gx}" y1="${pad.top}" x2="${gx}" y2="${pad.top + plotH}" stroke="#e3e7eb" />
        <line x1="${pad.left}" y1="${gy}" x2="${pad.left + plotW}" y2="${gy}" stroke="#e3e7eb" />
        <text x="${gx}" y="${H - 18}" text-anchor="middle" fill="#656e78" font-size="11">${v.toFixed(2)}</text>
        <text x="${pad.left - 10}" y="${Number(gy) + 4}" text-anchor="end" fill="#656e78" font-size="11">${v.toFixed(2)}</text>
      `;
    })
    .join("");

  const dots = points
    .map(
      (pt, idx) =>
        `<circle class="roc-pt" data-idx="${idx}" cx="${toX(pt.fpr).toFixed(2)}" cy="${toY(pt.tpr).toFixed(2)}" r="4" fill="#0b4fe4" stroke="#ffffff" stroke-width="1.5" style="cursor:pointer;" />`
    )
    .join("");

  let opMarkup = "";
  if (
    operatingPoint &&
    operatingPoint.fpr !== null &&
    operatingPoint.fpr !== undefined &&
    operatingPoint.tpr !== null &&
    operatingPoint.tpr !== undefined
  ) {
    const ox = toX(operatingPoint.fpr).toFixed(2);
    const oy = toY(operatingPoint.tpr).toFixed(2);
    opMarkup = `
      <line x1="${ox}" y1="${pad.top}" x2="${ox}" y2="${pad.top + plotH}" stroke="rgba(156, 51, 24, 0.35)" stroke-dasharray="3 3" />
      <line x1="${pad.left}" y1="${oy}" x2="${pad.left + plotW}" y2="${oy}" stroke="rgba(156, 51, 24, 0.35)" stroke-dasharray="3 3" />
      <circle cx="${ox}" cy="${oy}" r="7.5" fill="none" stroke="#9c3318" stroke-width="2.2" />
      <circle cx="${ox}" cy="${oy}" r="3.5" fill="#9c3318" />
    `;
    if (readout) {
      readout.textContent = `Operating point @ ${operatingPoint.threshold.toFixed(2)}: TPR ${(operatingPoint.tpr * 100).toFixed(0)}%, FPR ${(operatingPoint.fpr * 100).toFixed(0)}%`;
    }
  }

  wrap.innerHTML = `
    <svg class="roc-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC Curve with AUC ${auc ?? "N/A"}">
      <defs>
        <linearGradient id="rocAreaDay" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(11, 79, 228, 0.2)" />
          <stop offset="100%" stop-color="rgba(11, 79, 228, 0.02)" />
        </linearGradient>
      </defs>
      ${gridLines}
      <line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="#b6bdc5" stroke-dasharray="5 5" stroke-width="1.5" />
      <path d="${areaPath}" fill="url(#rocAreaDay)" />
      <path d="${linePath}" fill="none" stroke="#0b4fe4" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
      ${dots}
      ${opMarkup}
      <text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" fill="#484f58" font-size="12">False Positive Rate (1 - Specificity)</text>
      <text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" fill="#484f58" font-size="12" transform="rotate(-90 14 ${pad.top + plotH / 2})">True Positive Rate (Sensitivity)</text>
    </svg>
  `;

  wrap.querySelectorAll(".roc-pt").forEach((dot) => {
    dot.addEventListener("mouseenter", () => {
      const pt = points[Number(dot.dataset.idx)];
      if (readout && pt) {
        readout.textContent = `Threshold ${pt.threshold.toFixed(2)}: TPR ${(pt.tpr * 100).toFixed(0)}%, FPR ${(pt.fpr * 100).toFixed(0)}%`;
      }
    });
  });
}

function renderDeferralAndSplits(report) {
  const d = report.deferral_summary;
  const total = Math.max(d.total_samples, 1);
  const bar = document.getElementById("deferral-bar");
  bar.replaceChildren();
  [
    ["deferral-seg-assessed", (d.assessed_count / total) * 100],
    ["deferral-seg-uncertain", (d.uncertain_deferred / total) * 100],
    ["deferral-seg-quality", (d.quality_rejected / total) * 100],
  ].forEach(([cls, pct]) => {
    const seg = document.createElement("div");
    seg.className = cls;
    seg.style.width = `${pct}%`;
    bar.appendChild(seg);
  });

  const legend = document.getElementById("deferral-legend");
  legend.replaceChildren();
  [
    ["Assessed", d.assessed_count],
    ["Uncertain Band", d.uncertain_deferred],
    ["Quality Rejected", d.quality_rejected],
  ].forEach(([label, count]) => {
    const card = document.createElement("div");
    const sp = document.createElement("span");
    sp.textContent = label;
    const st = document.createElement("strong");
    st.textContent = String(count);
    card.appendChild(sp);
    card.appendChild(st);
    legend.appendChild(card);
  });

  const si = report.split_integrity;
  const box = document.getElementById("split-integrity-box");
  box.replaceChildren();
  if (si) {
    const modeNote = si.patient_grouping_used
      ? `Patient-grouped splitting active (${si.patient_overlap_count} overlapping patients across train/val/test).`
      : si.warning || "Stratified image-level split used.";
    const title = document.createElement("strong");
    title.textContent = "Split Integrity: ";
    box.appendChild(title);
    box.appendChild(document.createTextNode(modeNote));
    box.appendChild(document.createElement("br"));
    const countsSpan = document.createElement("span");
    countsSpan.textContent =
      `Train: ${si.counts_by_split.train.total} imgs (${si.patients_by_split.train} pts)  |  ` +
      `Val: ${si.counts_by_split.val.total} imgs (${si.patients_by_split.val} pts)  |  ` +
      `Test: ${si.counts_by_split.test.total} imgs (${si.patients_by_split.test} pts)`;
    box.appendChild(countsSpan);
  }
}

function renderImportanceBars(topFeatures) {
  const wrap = document.getElementById("importance-bars");
  wrap.replaceChildren();
  const shown = topFeatures.slice(0, 8);
  const maxImp = Math.max(...shown.map((f) => f.importance), 0.01);

  shown.forEach((feat) => {
    const row = document.createElement("div");
    row.className = "imp-row";

    const lbl = document.createElement("span");
    lbl.className = "imp-label";
    lbl.title = String(feat.description || "");
    lbl.textContent = String(feat.description || "");

    const val = document.createElement("span");
    val.className = "imp-val tabular-num";
    val.textContent = `${(feat.importance * 100).toFixed(1)}%`;

    const track = document.createElement("div");
    track.className = "imp-track";
    const fill = document.createElement("div");
    fill.className = "imp-fill";
    fill.style.width = `${(feat.importance / maxImp) * 100}%`;
    track.appendChild(fill);

    row.appendChild(lbl);
    row.appendChild(val);
    row.appendChild(track);
    wrap.appendChild(row);
  });
}

function renderEvalSamplesTable(rows) {
  const tbody = document.getElementById("eval-samples-tbody");
  tbody.replaceChildren();
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    const outcomeText =
      row.deferral_reason === "quality_gate_failed"
        ? "Unable to Assess (Quality)"
        : row.deferral_reason === "model_uncertainty_band"
        ? "Unable to Assess (Uncertain)"
        : row.predicted_binary === 1
        ? "Higher Research Signal"
        : "Lower Research Signal";

    const qClass = row.quality_passed ? "is-pass" : "is-fail";
    const oClass =
      row.status === "unable_to_assess" ? "is-fail" : row.predicted_binary === 1 ? "is-pos" : "is-neg";

    const tdId = document.createElement("td");
    const idStrong = document.createElement("strong");
    idStrong.textContent = String(row.image_id || "");
    tdId.appendChild(idStrong);

    const tdPt = document.createElement("td");
    tdPt.textContent = String(row.patient_id || "-");

    const tdGrade = document.createElement("td");
    tdGrade.className = "tabular-num";
    tdGrade.textContent = `Grade ${row.raw_grade} (${row.true_binary === 1 ? "Referable" : "Non-Ref"})`;

    const tdQual = document.createElement("td");
    const qSpan = document.createElement("span");
    qSpan.className = `status-tag ${qClass}`;
    qSpan.textContent = row.quality_passed
      ? `Pass (${row.quality_score.toFixed(0)})`
      : `Flagged (${row.quality_score.toFixed(0)})`;
    tdQual.appendChild(qSpan);

    const tdScore = document.createElement("td");
    tdScore.className = "tabular-num";
    tdScore.textContent = row.research_score === null ? "N/A" : row.research_score.toFixed(2);

    const tdOut = document.createElement("td");
    const oSpan = document.createElement("span");
    oSpan.className = `status-tag ${oClass}`;
    oSpan.textContent = outcomeText;
    tdOut.appendChild(oSpan);

    tr.appendChild(tdId);
    tr.appendChild(tdPt);
    tr.appendChild(tdGrade);
    tr.appendChild(tdQual);
    tr.appendChild(tdScore);
    tr.appendChild(tdOut);

    tr.addEventListener("click", async () => {
      switchView("inspector");
      if (appState.samples.length === 0) await loadSamplesCatalog();
      await inspectSample(row.image_id);
    });
    tbody.appendChild(tr);
  });
}

/* ==========================================================================
   Events & Boot
   ========================================================================== */

function bindEvents() {
  document.querySelectorAll(".nav-link").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jumpView));
  });
  document.querySelectorAll("[data-nav-trigger]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.preventDefault();
      switchView(el.dataset.navTrigger);
    });
  });

  ["filter-split", "filter-quality", "filter-label"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", loadSamplesCatalog);
  });
  let searchTimer = null;
  document.getElementById("sample-search")?.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadSamplesCatalog, 200);
  });

  document.getElementById("reveal-labels-toggle")?.addEventListener("change", (ev) => {
    appState.revealLabels = Boolean(ev.target.checked);
    renderSampleList(appState.samples);
    if (appState.currentAnalysis) {
      renderAnalysisResult(appState.currentAnalysis);
    }
  });

  document.getElementById("pick-clean-btn")?.addEventListener("click", async () => {
    document.getElementById("filter-split").value = "test";
    document.getElementById("filter-quality").value = "passed";
    document.getElementById("filter-label").value = "all";
    document.getElementById("sample-search").value = "";
    await loadSamplesCatalog();
    const target = appState.samples.find((s) => s.quality_passed && s.cached_status === "assessed");
    if (target) await inspectSample(target.image_id);
  });

  document.getElementById("pick-failed-btn")?.addEventListener("click", async () => {
    document.getElementById("filter-split").value = "all";
    document.getElementById("filter-quality").value = "failed";
    document.getElementById("filter-label").value = "all";
    document.getElementById("sample-search").value = "";
    await loadSamplesCatalog();
  });

  document.getElementById("pick-uncertain-btn")?.addEventListener("click", async () => {
    document.getElementById("filter-split").value = "test";
    document.getElementById("filter-quality").value = "passed";
    document.getElementById("filter-label").value = "all";
    document.getElementById("sample-search").value = "";
    await loadSamplesCatalog();
    const target = appState.samples.find(
      (s) => s.quality_passed && s.cached_status === "unable_to_assess"
    );
    if (target) await inspectSample(target.image_id);
  });

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.evalSubset = btn.dataset.evalSubset;
      document.querySelectorAll(".seg-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-checked", active ? "true" : "false");
      });
      renderEvaluationReport();
    });
  });

  let simTimer = null;
  const scheduleSimulation = () => {
    syncPolicySliders();
    clearTimeout(simTimer);
    simTimer = setTimeout(runThresholdSimulation, 75);
  };

  document.getElementById("slider-threshold")?.addEventListener("input", (ev) => {
    appState.simThreshold = Number(ev.target.value);
    scheduleSimulation();
  });

  document.getElementById("slider-uncertainty")?.addEventListener("input", (ev) => {
    appState.simHalfWidth = Number(ev.target.value);
    scheduleSimulation();
  });

  document.getElementById("reset-policy-btn")?.addEventListener("click", () => {
    if (!appState.evaluation) return;
    const pol = appState.evaluation.decision_policy;
    appState.simThreshold = Number(pol.decision_threshold);
    appState.simHalfWidth = Number(((pol.uncertainty_high - pol.uncertainty_low) / 2).toFixed(2));
    appState.simulatedEval = null;
    syncPolicySliders();
    renderEvaluationReport();
  });
}

async function boot() {
  bindEvents();
  await loadMotionLibraries();
  const shutterController = initSplitShutter();
  initChoreography();
  initInspectorLoupe();
  await loadInitialStatus(shutterController);
}

boot();
