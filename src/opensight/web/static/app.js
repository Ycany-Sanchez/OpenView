/* ==========================================================================
   OpenSight Frontend Controller
   Spatial Liquid Glass Choreography (Lenis + GSAP ScrollTrigger + Flip)
   + Live Refractive Ophthalmoscope Lens + Sample Inspector + Evaluation View
   ========================================================================== */

let LenisLib = null;
let gsap = null;
let ScrollTrigger = null;
let Flip = null;

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const isCoarsePointer = window.matchMedia("(pointer: coarse)").matches;

const appState = {
  activeView: "overview",
  status: null,
  heroSpecimen: null,
  activeHeroLayer: "green_clahe",
  samples: [],
  selectedImageId: null,
  currentAnalysis: null,
  activeStageKey: "original",
  evaluation: null,
  evalSubset: "assessed",
  lenis: null,
  gsapCtx: null,
};

async function loadMotionLibraries() {
  if (reducedMotion) return;
  try {
    const [lenisMod, gsapMod, stMod, flipMod] = await Promise.all([
      import("https://cdn.jsdelivr.net/npm/lenis@1/+esm"),
      import("https://cdn.jsdelivr.net/npm/gsap@3/+esm"),
      import("https://cdn.jsdelivr.net/npm/gsap@3/ScrollTrigger/+esm"),
      import("https://cdn.jsdelivr.net/npm/gsap@3/Flip/+esm"),
    ]);
    LenisLib = lenisMod.default;
    gsap = gsapMod.default;
    ScrollTrigger = stMod.ScrollTrigger;
    Flip = flipMod.Flip;
    gsap.registerPlugin(ScrollTrigger, Flip);
  } catch (_err) {
    // Graceful offline fallback: all UI and interactions stay fully functional
    LenisLib = null;
    gsap = null;
  }
}

async function fetchJson(url) {
  const resp = await fetch(url);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const msg = data.error || `Request failed (${resp.status})`;
    throw new Error(msg);
  }
  return data;
}

/* ==========================================================================
   Fluid Liquid-Glass Pill Positioning (GSAP Flip or smooth CSS fallback)
   ========================================================================== */

function positionIndicator(container, indicator, activeBtn, animate = true) {
  if (!container || !indicator || !activeBtn) return;
  const cRect = container.getBoundingClientRect();
  const bRect = activeBtn.getBoundingClientRect();
  const x = bRect.left - cRect.left;
  const y = bRect.top - cRect.top;
  const w = bRect.width;
  const h = bRect.height;

  if (gsap && animate && !reducedMotion) {
    gsap.to(indicator, {
      x: x - 5,
      y: y - 5,
      width: w,
      height: h,
      duration: 0.48,
      ease: "power3.inOut",
      overwrite: true,
    });
  } else {
    indicator.style.transform = `translate3d(${x - 5}px, ${y - 5}px, 0)`;
    indicator.style.width = `${w}px`;
    indicator.style.height = `${h}px`;
  }
}

/* ==========================================================================
   Lenis + GSAP ScrollTrigger Choreography
   ========================================================================== */

function initChoreography() {
  if (reducedMotion || !gsap) return;

  if (LenisLib && !appState.lenis) {
    const lenis = new LenisLib({ lerp: 0.09, smoothWheel: true });
    if (ScrollTrigger) {
      lenis.on("scroll", ScrollTrigger.update);
    }
    const tick = (time) => lenis.raf(time * 1000);
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    appState.lenis = lenis;
  }

  if (appState.gsapCtx) {
    appState.gsapCtx.revert();
  }

  appState.gsapCtx = gsap.context(() => {
    // Crisp entrance for hero elements without trapping invisible on JS failure
    gsap.from("[data-reveal='hero']", {
      y: 26,
      opacity: 0,
      duration: 0.85,
      stagger: 0.09,
      ease: "power3.out",
      clearProps: "transform,opacity",
    });

    gsap.from("[data-reveal='optics']", {
      scale: 0.94,
      opacity: 0,
      duration: 0.95,
      ease: "power3.out",
      clearProps: "transform,opacity",
    });

    if (ScrollTrigger) {
      document.querySelectorAll("[data-scroll-reveal]").forEach((el) => {
        gsap.from(el, {
          y: 34,
          opacity: 0,
          duration: 0.85,
          ease: "power3.out",
          clearProps: "transform,opacity",
          scrollTrigger: {
            trigger: el,
            start: "top 84%",
            once: true,
          },
        });
      });

      // Gentle parallax drift on floating optical apertures
      gsap.to(".aperture-elevated", {
        y: -44,
        ease: "none",
        scrollTrigger: {
          trigger: "#chapter-quality",
          start: "top bottom",
          end: "bottom top",
          scrub: 0.9,
        },
      });
    }
  });
}

/* ==========================================================================
   Signature Interactive Toy: Refractive Ophthalmoscope Lens
   ========================================================================== */

function initOphthalmoscopeLens() {
  const stage = document.getElementById("optical-stage");
  const lens = document.getElementById("refractive-lens");
  const revealImg = document.getElementById("lens-reveal-img");
  const dock = document.getElementById("spectral-dock");
  const dockIndicator = document.getElementById("spectral-pill-indicator");
  const hint = document.getElementById("lens-hint");

  if (!stage || !lens || !revealImg) return;

  if (isCoarsePointer) {
    stage.classList.add("is-coarse");
    if (hint) {
      hint.textContent = "Tap anywhere on the retina to position the refractive lens and switch spectral layers below.";
    }
  }

  const ZOOM = 1.24;

  const updateLensPosition = (relX, relY, instant = false) => {
    const rect = stage.getBoundingClientRect();
    const w = rect.width || 440;
    const h = rect.height || 440;
    const lensW = lens.offsetWidth || 192;
    const lensH = lens.offsetHeight || 192;

    // Keep lens centered smoothly inside circular aperture
    const clampedX = Math.max(lensW * 0.25, Math.min(w - lensW * 0.25, relX));
    const clampedY = Math.max(lensH * 0.25, Math.min(h - lensH * 0.25, relY));

    // Sync magnified inner image so refracted layer aligns seamlessly with underlying fundus
    revealImg.style.width = `${w}px`;
    revealImg.style.height = `${h}px`;
    const imgTx = lensW / 2 - clampedX * ZOOM;
    const imgTy = lensH / 2 - clampedY * ZOOM;

    // Rotate directional specular caustic highlight based on pointer vector from center
    const angleDeg = (Math.atan2(clampedY - h / 2, clampedX - w / 2) * 180) / Math.PI + 135;
    stage.style.setProperty("--specular-deg", `${angleDeg.toFixed(1)}deg`);

    if (gsap && !reducedMotion && !instant) {
      gsap.to(lens, {
        x: clampedX,
        y: clampedY,
        duration: 0.28,
        ease: "power3.out",
        overwrite: "auto",
      });
      gsap.to(revealImg, {
        x: imgTx,
        y: imgTy,
        scale: ZOOM,
        duration: 0.28,
        ease: "power3.out",
        overwrite: "auto",
      });
    } else {
      lens.style.transform = `translate3d(${clampedX}px, ${clampedY}px, 0)`;
      revealImg.style.transform = `translate3d(${imgTx}px, ${imgTy}px, 0) scale(${ZOOM})`;
    }
  };

  // Place lens slightly off-center over the vascular arcade on initial load
  const recenter = () => {
    const rect = stage.getBoundingClientRect();
    updateLensPosition(rect.width * 0.56, rect.height * 0.46, true);
  };
  recenter();
  window.addEventListener("resize", recenter);

  if (!isCoarsePointer && !reducedMotion) {
    stage.addEventListener("pointermove", (ev) => {
      const rect = stage.getBoundingClientRect();
      updateLensPosition(ev.clientX - rect.left, ev.clientY - rect.top, false);
    });
    stage.addEventListener("pointerleave", () => {
      const rect = stage.getBoundingClientRect();
      updateLensPosition(rect.width * 0.56, rect.height * 0.46, false);
    });
  } else {
    stage.addEventListener("click", (ev) => {
      const rect = stage.getBoundingClientRect();
      updateLensPosition(ev.clientX - rect.left, ev.clientY - rect.top, reducedMotion);
    });
  }

  // Keyboard accessibility for lens movement
  let kbX = 0.56;
  let kbY = 0.46;
  stage.addEventListener("keydown", (ev) => {
    const step = 0.06;
    if (ev.key === "ArrowLeft") kbX = Math.max(0.22, kbX - step);
    else if (ev.key === "ArrowRight") kbX = Math.min(0.78, kbX + step);
    else if (ev.key === "ArrowUp") kbY = Math.max(0.22, kbY - step);
    else if (ev.key === "ArrowDown") kbY = Math.min(0.78, kbY + step);
    else return;
    ev.preventDefault();
    const rect = stage.getBoundingClientRect();
    updateLensPosition(rect.width * kbX, rect.height * kbY, reducedMotion);
  });

  // Fluid Spectral Layer Dock switching
  const layerButtons = dock ? Array.from(dock.querySelectorAll(".spectral-btn")) : [];
  const selectSpectralLayer = (layerKey, animate = true) => {
    appState.activeHeroLayer = layerKey;
    layerButtons.forEach((btn) => {
      const active = btn.dataset.layer === layerKey;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
      if (active) positionIndicator(dock, dockIndicator, btn, animate);
    });

    if (appState.heroSpecimen && appState.heroSpecimen.layers[layerKey]) {
      revealImg.src = appState.heroSpecimen.layers[layerKey];
      revealImg.classList.add("is-loaded");
    }
    const labelMap = {
      green_clahe: "Green CLAHE",
      normalized: "Illumination Normalized",
      candidate_overlay: "Candidate Regions",
      cropped: "Canonical Fundus (1.24x)",
    };
    const pill = document.getElementById("hero-specimen-label");
    if (pill && appState.heroSpecimen) {
      const tag = appState.heroSpecimen.is_synthetic ? "Synthetic" : "Dataset";
      pill.textContent = `${tag} ${appState.heroSpecimen.image_id} | Lens: ${labelMap[layerKey] || ""}`;
    }
  };

  layerButtons.forEach((btn) => {
    btn.addEventListener("click", () => selectSpectralLayer(btn.dataset.layer, true));
  });

  requestAnimationFrame(() => selectSpectralLayer(appState.activeHeroLayer, false));
  window.addEventListener("resize", () => {
    const active = dock?.querySelector(".spectral-btn.is-active");
    if (active) positionIndicator(dock, dockIndicator, active, false);
  });

  return { selectSpectralLayer };
}

/* ==========================================================================
   View Switching (Overview / Sample Inspector / Evaluation)
   ========================================================================== */

function switchView(viewName, animate = true) {
  appState.activeView = viewName;
  document.querySelectorAll(".app-view").forEach((sec) => {
    const isTarget = sec.id === `view-${viewName}`;
    sec.hidden = !isTarget;
    sec.classList.toggle("is-active", isTarget);
  });

  const navDock = document.querySelector(".liquid-nav-dock");
  const navIndicator = document.getElementById("nav-pill-indicator");
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    const active = btn.dataset.view === viewName;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", active ? "true" : "false");
    if (active) positionIndicator(navDock, navIndicator, btn, animate);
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
   Hydrate System Status & Hero Specimen
   ========================================================================== */

async function loadInitialStatus(lensController) {
  try {
    const [status, specimen] = await Promise.all([
      fetchJson("/api/status"),
      fetchJson("/api/hero-specimen"),
    ]);
    appState.status = status;
    appState.heroSpecimen = specimen;

    // Global safety ribbon & mode badge
    const safetyEl = document.getElementById("global-safety-text");
    if (safetyEl) safetyEl.textContent = status.project.research_notice;

    const modeTag = document.getElementById("dataset-mode-tag");
    if (modeTag) {
      modeTag.textContent = status.dataset.is_synthetic
        ? "Synthetic Demo Mode"
        : status.dataset.display_name;
      modeTag.classList.toggle("is-synthetic", Boolean(status.dataset.is_synthetic));
    }

    // Hero facts & optical gate numbers
    const dsSummary = document.getElementById("hero-dataset-summary");
    if (dsSummary) {
      const kind = status.dataset.is_synthetic ? "Synthetic demo" : "Public dataset";
      dsSummary.textContent = `${kind}: ${status.dataset.total_images} fundus images`;
    }
    const splitSummary = document.getElementById("hero-split-summary");
    if (splitSummary && status.splits) {
      splitSummary.textContent = status.splits.patient_grouping_used
        ? `Patient-grouped splits (${status.splits.patient_overlap_count} overlap)`
        : "Stratified image-level split (no patient IDs)";
    }

    const qt = status.quality_thresholds;
    const setTxt = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val;
    };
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

    // Populate hero fundus optical stage
    const baseImg = document.getElementById("stage-base-img");
    if (baseImg && specimen.layers.cropped) {
      baseImg.src = specimen.layers.cropped;
      baseImg.classList.add("is-loaded");
    }
    if (lensController) {
      lensController.selectSpectralLayer(appState.activeHeroLayer, false);
    }
  } catch (err) {
    const modeTag = document.getElementById("dataset-mode-tag");
    if (modeTag) modeTag.textContent = "Setup required";
    const pill = document.getElementById("hero-specimen-label");
    if (pill) pill.textContent = err.message;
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
    if (countEl) countEl.textContent = `${data.filtered_count} of ${data.total} images`;

    if (data.samples.length > 0) {
      const stillVisible = data.samples.some((s) => s.image_id === appState.selectedImageId);
      if (!stillVisible) {
        await inspectSample(data.samples[0].image_id);
      }
    }
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    }
  }
}

function renderSampleList(samples) {
  const listEl = document.getElementById("sample-list");
  if (!listEl) return;
  listEl.innerHTML = "";

  if (samples.length === 0) {
    const empty = document.createElement("p");
    empty.className = "panel-caption";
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
    splitTag.textContent = `${item.split || "data"} / G${item.raw_grade}`;
    sub.appendChild(splitTag);

    const qTag = document.createElement("span");
    qTag.className = `status-tag ${item.quality_passed ? "is-pass" : "is-fail"}`;
    qTag.textContent = item.quality_passed ? "Quality OK" : item.synthetic_degradation || "Flagged";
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

  // Highlight selected item in sidebar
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
  const metaParts = [
    s.image_id || "Image",
    s.is_synthetic ? "Synthetic Demo" : "Dataset Image",
    s.split ? `Split: ${s.split}` : null,
    s.patient_id ? `Patient: ${s.patient_id}` : null,
    s.raw_grade !== undefined ? `Dataset Grade ${s.raw_grade} (${s.binary_label === 1 ? "Referable DR" : "Non-Referable"})` : null,
  ].filter(Boolean);

  document.getElementById("sample-meta-line").textContent = metaParts.join("  |  ");
  document.getElementById("outcome-heading").textContent = data.outcome_label;
  document.getElementById("outcome-score").textContent =
    data.research_score === null ? "N/A" : data.research_score.toFixed(2);
  document.getElementById("outcome-explanation").textContent = data.explanation;
  document.getElementById("outcome-safety-note").textContent = data.research_disclaimer;

  // Position uncertainty band & score marker
  const uLow = data.uncertainty_band.low;
  const uHigh = data.uncertainty_band.high;
  const zoneEl = document.getElementById("gauge-uncertainty-zone");
  if (zoneEl) {
    zoneEl.style.left = `${uLow * 100}%`;
    zoneEl.style.width = `${(uHigh - uLow) * 100}%`;
  }
  document.getElementById("gauge-low-label").textContent = uLow.toFixed(2);
  document.getElementById("gauge-thr-label").textContent = data.decision_threshold.toFixed(2);
  document.getElementById("gauge-high-label").textContent = uHigh.toFixed(2);

  const marker = document.getElementById("gauge-marker");
  if (marker) {
    if (data.research_score === null) {
      marker.hidden = true;
    } else {
      marker.hidden = false;
      marker.style.left = `${Math.max(1, Math.min(99, data.research_score * 100))}%`;
    }
  }

  // Render OpenCV preprocessing stage strip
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

  // Render Quality Gate Checks
  const overallBadge = document.getElementById("overall-quality-score");
  overallBadge.textContent = data.quality.passed
    ? `Passed (${data.quality.overall_score.toFixed(0)}/100)`
    : `Flagged (${data.quality.overall_score.toFixed(0)}/100)`;
  overallBadge.className = `overall-quality-badge tabular-num ${
    data.quality.passed ? "is-pass" : "is-fail"
  }`;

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

  // Render Candidate Counts & Top OpenCV Features
  const candEl = document.getElementById("candidate-summary");
  candEl.textContent = `${data.candidate_counts.dark_candidates} dark / ${data.candidate_counts.bright_candidates} bright candidates`;

  const fList = document.getElementById("feature-highlights-list");
  fList.innerHTML = "";
  if (!data.feature_highlights || data.feature_highlights.length === 0) {
    const msg = document.createElement("p");
    msg.className = "panel-caption";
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
      right.innerHTML = `<strong>${feat.value.toFixed(3)}</strong><br/><span>${sign}${feat.z_score.toFixed(1)} SD</span>`;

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
   VIEW 3: EVALUATION DASHBOARD
   ========================================================================== */

async function loadEvaluationView() {
  const errBox = document.getElementById("eval-error");
  if (errBox) errBox.hidden = true;

  try {
    const report = await fetchJson("/api/evaluation");
    appState.evaluation = report;
    renderEvaluationReport();
  } catch (err) {
    if (errBox) {
      errBox.textContent = err.message;
      errBox.hidden = false;
    }
  }
}

function fmtPct(val) {
  return val === null || val === undefined ? "N/A" : `${(val * 100).toFixed(1)}%`;
}

function renderEvaluationReport() {
  const report = appState.evaluation;
  if (!report) return;

  document.getElementById("eval-clinical-notice").textContent = report.clinical_limitation_notice;
  const ds = report.dataset;
  document.getElementById("eval-dataset-subtitle").textContent =
    `${ds.display_name} (${report.split_name} split, label: ${ds.target_label_display})`;

  const metrics =
    appState.evalSubset === "assessed"
      ? report.assessed_metrics
      : report.all_quality_passing_metrics;
  const def = report.deferral_summary;

  document.getElementById("metric-sensitivity").textContent = fmtPct(metrics.sensitivity);
  document.getElementById("metric-specificity").textContent = fmtPct(metrics.specificity);
  document.getElementById("metric-roc-auc").textContent =
    metrics.roc_auc === null ? "N/A" : metrics.roc_auc.toFixed(3);
  document.getElementById("metric-roc-note").textContent =
    metrics.roc_auc_note || "Receiver operating characteristic area under curve";
  document.getElementById("metric-coverage").textContent = fmtPct(def.coverage_rate);
  document.getElementById("metric-coverage-note").textContent =
    `${def.assessed_count} assessed of ${def.total_samples} held-out test images`;

  // Confusion Matrix
  const cm = metrics.confusion_matrix;
  document.getElementById("cm-sample-count").textContent = `n = ${metrics.n_samples}`;
  document.getElementById("cm-tn").textContent = String(cm.tn);
  document.getElementById("cm-fp").textContent = String(cm.fp);
  document.getElementById("cm-fn").textContent = String(cm.fn);
  document.getElementById("cm-tp").textContent = String(cm.tp);

  const secRow = document.getElementById("secondary-metrics-row");
  secRow.innerHTML = `
    <span>Precision (PPV): <strong>${fmtPct(metrics.precision)}</strong></span>
    <span>NPV: <strong>${fmtPct(metrics.npv)}</strong></span>
    <span>F1 Score: <strong>${fmtPct(metrics.f1_score)}</strong></span>
    <span>Accuracy: <strong>${fmtPct(metrics.accuracy)}</strong></span>
  `;

  renderRocSvg(metrics.roc_curve, metrics.roc_auc);
  renderDeferralAndSplits(report);
  renderImportanceBars(report.top_features || []);
  renderEvalSamplesTable(report.samples || []);
}

function renderRocSvg(points, auc) {
  const wrap = document.getElementById("roc-svg-wrap");
  const readout = document.getElementById("roc-hover-readout");
  if (!wrap) return;

  if (!points || points.length < 2) {
    wrap.innerHTML = `<p class="panel-caption">ROC curve requires both positive and negative samples in the selected subset.</p>`;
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
        <line x1="${gx}" y1="${pad.top}" x2="${gx}" y2="${pad.top + plotH}" stroke="rgba(206,232,255,0.1)" />
        <line x1="${pad.left}" y1="${gy}" x2="${pad.left + plotW}" y2="${gy}" stroke="rgba(206,232,255,0.1)" />
        <text x="${gx}" y="${H - 18}" text-anchor="middle" fill="#8ca6be" font-size="11">${v.toFixed(2)}</text>
        <text x="${pad.left - 10}" y="${Number(gy) + 4}" text-anchor="end" fill="#8ca6be" font-size="11">${v.toFixed(2)}</text>
      `;
    })
    .join("");

  const dots = points
    .map(
      (pt, idx) =>
        `<circle class="roc-pt" data-idx="${idx}" cx="${toX(pt.fpr).toFixed(2)}" cy="${toY(pt.tpr).toFixed(2)}" r="4.5" fill="#b6e1ff" stroke="#061321" stroke-width="1.5" style="cursor:pointer;" />`
    )
    .join("");

  wrap.innerHTML = `
    <svg class="roc-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="ROC Curve with AUC ${auc ?? "N/A"}">
      <defs>
        <linearGradient id="rocAreaGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(124, 196, 248, 0.34)" />
          <stop offset="100%" stop-color="rgba(124, 196, 248, 0.02)" />
        </linearGradient>
      </defs>
      ${gridLines}
      <line x1="${toX(0)}" y1="${toY(0)}" x2="${toX(1)}" y2="${toY(1)}" stroke="rgba(242,180,99,0.45)" stroke-dasharray="5 5" stroke-width="1.5" />
      <path d="${areaPath}" fill="url(#rocAreaGrad)" />
      <path d="${linePath}" fill="none" stroke="#7cc4f8" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" />
      ${dots}
      <text x="${pad.left + plotW / 2}" y="${H - 2}" text-anchor="middle" fill="#aec4d8" font-size="12">False Positive Rate (1 - Specificity)</text>
      <text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" fill="#aec4d8" font-size="12" transform="rotate(-90 14 ${pad.top + plotH / 2})">True Positive Rate (Sensitivity)</text>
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
  bar.innerHTML = `
    <div class="deferral-seg-assessed" style="width:${(d.assessed_count / total) * 100}%"></div>
    <div class="deferral-seg-uncertain" style="width:${(d.uncertain_deferred / total) * 100}%"></div>
    <div class="deferral-seg-quality" style="width:${(d.quality_rejected / total) * 100}%"></div>
  `;

  document.getElementById("deferral-legend").innerHTML = `
    <div><span>Assessed</span><strong>${d.assessed_count}</strong></div>
    <div><span>Uncertain Band</span><strong>${d.uncertain_deferred}</strong></div>
    <div><span>Quality Rejected</span><strong>${d.quality_rejected}</strong></div>
  `;

  const si = report.split_integrity;
  const box = document.getElementById("split-integrity-box");
  if (si) {
    const modeNote = si.patient_grouping_used
      ? `Patient-grouped splitting active (${si.patient_overlap_count} overlapping patients across train/val/test).`
      : si.warning || "Stratified image-level split used.";
    box.innerHTML = `
      <strong>Split Integrity:</strong> ${modeNote}<br/>
      <span>Train: ${si.counts_by_split.train.total} imgs (${si.patients_by_split.train} pts) &nbsp;|&nbsp; Val: ${si.counts_by_split.val.total} imgs (${si.patients_by_split.val} pts) &nbsp;|&nbsp; Test: ${si.counts_by_split.test.total} imgs (${si.patients_by_split.test} pts)</span>
    `;
  }
}

function renderImportanceBars(topFeatures) {
  const wrap = document.getElementById("importance-bars");
  wrap.innerHTML = "";
  const shown = topFeatures.slice(0, 8);
  const maxImp = Math.max(...shown.map((f) => f.importance), 0.01);

  shown.forEach((feat) => {
    const row = document.createElement("div");
    row.className = "imp-row";
    row.innerHTML = `
      <span class="imp-label" title="${feat.description}">${feat.description}</span>
      <span class="imp-val tabular-num">${(feat.importance * 100).toFixed(1)}%</span>
      <div class="imp-track"><div class="imp-fill" style="width:${(feat.importance / maxImp) * 100}%"></div></div>
    `;
    wrap.appendChild(row);
  });
}

function renderEvalSamplesTable(rows) {
  const tbody = document.getElementById("eval-samples-tbody");
  tbody.innerHTML = "";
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
    const oClass = row.status === "unable_to_assess" ? "is-fail" : row.predicted_binary === 1 ? "is-pos" : "is-neg";

    tr.innerHTML = `
      <td><strong>${row.image_id}</strong></td>
      <td>${row.patient_id || "—"}</td>
      <td class="tabular-num">Grade ${row.raw_grade} (${row.true_binary === 1 ? "Referable" : "Non-Ref"})</td>
      <td><span class="status-tag ${qClass}">${row.quality_passed ? `Pass (${row.quality_score.toFixed(0)})` : `Flagged (${row.quality_score.toFixed(0)})`}</span></td>
      <td class="tabular-num">${row.research_score === null ? "N/A" : row.research_score.toFixed(2)}</td>
      <td><span class="status-tag ${oClass}">${outcomeText}</span></td>
    `;
    tr.addEventListener("click", async () => {
      switchView("inspector", true);
      if (appState.samples.length === 0) {
        await loadSamplesCatalog();
      }
      await inspectSample(row.image_id);
    });
    tbody.appendChild(tr);
  });
}

/* ==========================================================================
   Wire Controls & Bootstrap
   ========================================================================== */

function bindEvents() {
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view, true));
  });
  document.querySelectorAll("[data-jump-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jumpView, true));
  });
  document.querySelectorAll("[data-nav-trigger]").forEach((el) => {
    el.addEventListener("click", (ev) => {
      ev.preventDefault();
      switchView(el.dataset.navTrigger, true);
    });
  });

  // Inspector filters
  ["filter-split", "filter-quality", "filter-label"].forEach((id) => {
    document.getElementById(id)?.addEventListener("change", loadSamplesCatalog);
  });
  let searchTimer = null;
  document.getElementById("sample-search")?.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadSamplesCatalog, 200);
  });

  // Quick demo sample pickers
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
    const target = appState.samples.find((s) => s.quality_passed && s.cached_status === "unable_to_assess");
    if (target) await inspectSample(target.image_id);
  });

  // Evaluation subset switch
  document.querySelectorAll(".eval-tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      appState.evalSubset = btn.dataset.evalSubset;
      document.querySelectorAll(".eval-tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-checked", active ? "true" : "false");
      });
      renderEvaluationReport();
    });
  });

  window.addEventListener("resize", () => {
    const navDock = document.querySelector(".liquid-nav-dock");
    const navIndicator = document.getElementById("nav-pill-indicator");
    const activePill = navDock?.querySelector(".nav-pill.is-active");
    if (activePill) positionIndicator(navDock, navIndicator, activePill, false);
  });
}

async function boot() {
  bindEvents();
  await loadMotionLibraries();

  // Position top nav liquid pill cleanly on first frame
  requestAnimationFrame(() => {
    const navDock = document.querySelector(".liquid-nav-dock");
    const navIndicator = document.getElementById("nav-pill-indicator");
    const activePill = navDock?.querySelector(".nav-pill.is-active");
    if (activePill) positionIndicator(navDock, navIndicator, activePill, false);
  });

  const lensController = initOphthalmoscopeLens();
  initChoreography();
  initInspectorLoupe();
  await loadInitialStatus(lensController);
}

boot();
