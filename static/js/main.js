(function () {
  "use strict";

  const fileInput = document.getElementById("leaf-file");
  const dropZone = document.getElementById("drop-zone");
  const placeholder = document.getElementById("drop-placeholder");
  const previewImg = document.getElementById("preview-img");
  const analyzeBtn = document.getElementById("analyze-btn");
  const clearBtn = document.getElementById("clear-btn");
  const form = document.getElementById("predict-form");
  const errorBox = document.getElementById("predict-error");

  const resultsEmpty = document.getElementById("results-empty");
  const resultsLoading = document.getElementById("results-loading");
  const resultsContent = document.getElementById("results-content");
  const detailsSection = document.getElementById("details-section");
  const gradcamPanel = document.getElementById("gradcam-panel");

  let selectedFile = null;

  function setSelectedFile(file) {
    errorBox.hidden = true;
    if (!file) {
      selectedFile = null;
      previewImg.hidden = true;
      placeholder.hidden = false;
      analyzeBtn.disabled = true;
      clearBtn.hidden = true;
      return;
    }

    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (ev) => {
      previewImg.src = ev.target.result;
      previewImg.hidden = false;
      placeholder.hidden = true;
      analyzeBtn.disabled = false;
      clearBtn.hidden = false;
    };
    reader.readAsDataURL(file);
  }

  fileInput.addEventListener("change", () => {
    setSelectedFile(fileInput.files[0] || null);
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("is-dragover");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("is-dragover");
  });

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("is-dragover");
    const file = e.dataTransfer?.files?.[0];
    if (file) {
      setSelectedFile(file);
    }
  });

  clearBtn.addEventListener("click", () => {
    fileInput.value = "";
    setSelectedFile(null);
    resultsContent.hidden = true;
    detailsSection.hidden = true;
    resultsEmpty.hidden = false;
  });

  function renderBulletList(ulEl, items) {
    ulEl.innerHTML = "";
    (items || []).forEach((item) => {
      const li = document.createElement("li");
      li.textContent = item;
      ulEl.appendChild(li);
    });
  }

  function renderPrediction(data) {
    const info = data.info;
    const titleEl = document.getElementById("res-title");
    titleEl.textContent = info.display;
    titleEl.style.color = info.color;

    document.getElementById("res-pathogen").textContent = info.pathogen;
    document.getElementById("res-confidence").textContent = `Confidence: ${(data.confidence * 100).toFixed(1)}%`;

    const sevEl = document.getElementById("res-severity");
    sevEl.textContent = `Severity: ${info.severity}`;
    sevEl.className = "badge " + (info.urgency === "low" ? "badge-green" : info.urgency === "medium" ? "badge-amber" : "badge-red");

    const urgEl = document.getElementById("res-urgency");
    urgEl.textContent = `${info.urgency.charAt(0).toUpperCase() + info.urgency.slice(1)} urgency`;
    urgEl.className = sevEl.className;

    const probsContainer = document.getElementById("res-probs");
    probsContainer.innerHTML = "";

    const colorMap = {
      "Early Blight": "#d97706",
      "Late Blight": "#b91c1c",
      Healthy: "#2f6f3e",
    };

    Object.entries(data.probabilities || {}).forEach(([label, prob]) => {
      const pct = (prob * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "prob-row";

      const labels = document.createElement("div");
      labels.className = "prob-labels";
      const nameSpan = document.createElement("span");
      nameSpan.textContent = label;
      const pctSpan = document.createElement("span");
      pctSpan.textContent = `${pct}%`;
      labels.appendChild(nameSpan);
      labels.appendChild(pctSpan);

      const track = document.createElement("div");
      track.className = "prob-track";
      const fill = document.createElement("div");
      fill.className = "prob-fill";
      fill.style.width = `${pct}%`;
      fill.style.backgroundColor = colorMap[label] || "#2f6f3e";
      track.appendChild(fill);

      row.appendChild(labels);
      row.appendChild(track);
      probsContainer.appendChild(row);
    });

    renderBulletList(document.getElementById("res-symptoms"), info.symptoms);
    renderBulletList(document.getElementById("res-treatment"), info.treatment);
    renderBulletList(document.getElementById("res-prevention"), info.prevention);

    const guidance = data.ai_guidance || {};
    document.getElementById("ai-confidence-tier").textContent = guidance.confidence_tier || "";
    document.getElementById("ai-guidance-summary").textContent = guidance.summary || "";
    renderBulletList(
      document.getElementById("res-natural"),
      guidance.natural_precautions || info.natural_precautions || []
    );

    if (data.gradcam_image && data.original_image) {
      document.getElementById("gradcam-orig").src = data.original_image;
      document.getElementById("gradcam-overlay").src = data.gradcam_image;
      gradcamPanel.hidden = false;
    } else {
      gradcamPanel.hidden = true;
    }

    resultsContent.hidden = false;
    detailsSection.hidden = false;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    errorBox.hidden = true;
    resultsEmpty.hidden = true;
    resultsContent.hidden = true;
    detailsSection.hidden = true;
    resultsLoading.hidden = false;
    analyzeBtn.disabled = true;

    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("gradcam", document.getElementById("gradcam-toggle").checked ? "true" : "false");

      const res = await fetch("/api/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "Prediction failed.");
      }
      renderPrediction(data);
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
      resultsEmpty.hidden = false;
    } finally {
      resultsLoading.hidden = true;
      analyzeBtn.disabled = false;
    }
  });
})();
