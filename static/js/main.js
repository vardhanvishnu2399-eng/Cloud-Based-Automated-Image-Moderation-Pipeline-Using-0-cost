(() => {
  const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024;
  const ALLOWED_EXTENSIONS = /\.(png|jpe?g|webp|gif)$/i;
  const ALLOWED_TYPES = new Set([
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
  ]);

  const imageInput = document.getElementById("imageInput");
  const dropZone = document.getElementById("dropZone");
  const uploadBtn = document.getElementById("uploadBtn");
  const changeImageBtn = document.getElementById("changeImageBtn");
  const clearImageBtn = document.getElementById("clearImageBtn");
  const checkImageBtn = document.getElementById("checkImageBtn");
  const uploadError = document.getElementById("uploadError");

  const previewContainer = document.getElementById("previewContainer");
  const imagePreview = document.getElementById("imagePreview");
  const metaFileName = document.getElementById("metaFileName");
  const metaFileSize = document.getElementById("metaFileSize");
  const metaDimensions = document.getElementById("metaDimensions");
  const metaFileType = document.getElementById("metaFileType");

  const resultsBadge = document.getElementById("resultsBadge");
  const resultsEmpty = document.getElementById("resultsEmpty");
  const resultsContent = document.getElementById("resultsContent");
  const resultsBanner = document.getElementById("resultsBanner");
  const resultsBannerTitle = document.getElementById("resultsBannerTitle");
  const resultsBannerMessage = document.getElementById("resultsBannerMessage");
  const resultDecision = document.getElementById("resultDecision");
  const resultEngine = document.getElementById("resultEngine");
  const resultLabel = document.getElementById("resultLabel");
  const resultConfidence = document.getElementById("resultConfidence");
  const scoreNormal = document.getElementById("scoreNormal");
  const scoreNsfw = document.getElementById("scoreNsfw");
  const resultImageInfo = document.getElementById("resultImageInfo");

  let selectedFile = null;
  let currentPreviewUrl = null;
  let isChecking = false;

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showError(message) {
    uploadError.textContent = message;
    uploadError.hidden = false;
  }

  function clearError() {
    uploadError.textContent = "";
    uploadError.hidden = true;
  }

  function revokePreviewUrl() {
    if (currentPreviewUrl) {
      URL.revokeObjectURL(currentPreviewUrl);
      currentPreviewUrl = null;
    }
  }

  function setResultsBadge(text, stateClass) {
    resultsBadge.textContent = text;
    resultsBadge.className = `badge ${stateClass}`;
  }

  function resetResultsPanel(hasFile) {
    resultsContent.hidden = true;
    resultsEmpty.hidden = false;
    if (hasFile) {
      setResultsBadge("Ready to Check", "badge-ready");
    } else {
      setResultsBadge("Waiting for Image", "badge-idle");
    }
  }

  function clearSelection() {
    selectedFile = null;
    imageInput.value = "";
    revokePreviewUrl();
    imagePreview.removeAttribute("src");
    previewContainer.hidden = true;
    dropZone.hidden = false;
    clearImageBtn.hidden = true;
    changeImageBtn.hidden = true;
    checkImageBtn.disabled = false;
    clearError();
    resetResultsPanel(false);
  }

  function isSupportedImage(file) {
    if (file.type && ALLOWED_TYPES.has(file.type.toLowerCase())) {
      return true;
    }
    return ALLOWED_EXTENSIONS.test(file.name || "");
  }

  function handleFileSelection(file) {
    clearError();
    if (!file) return;

    if (!isSupportedImage(file)) {
      showError("Please choose a valid image file (PNG, JPG, JPEG, WEBP, or GIF).");
      return;
    }

    if (file.size > MAX_FILE_SIZE_BYTES) {
      showError("Image exceeds the 10 MB limit. Please select a smaller file.");
      return;
    }

    selectedFile = file;
    revokePreviewUrl();
    currentPreviewUrl = URL.createObjectURL(file);

    imagePreview.onload = () => {
      metaDimensions.textContent = `${imagePreview.naturalWidth} × ${imagePreview.naturalHeight} px`;
    };
    imagePreview.onerror = () => {
      showError("Unable to render a preview for the selected file.");
      clearSelection();
    };
    imagePreview.src = currentPreviewUrl;

    metaFileName.textContent = file.name;
    metaFileName.title = file.name;
    metaFileSize.textContent = formatBytes(file.size);
    metaDimensions.textContent = "Loading…";
    metaFileType.textContent = file.type
      ? file.type.replace("image/", "").toUpperCase()
      : (file.name.split(".").pop() || "IMAGE").toUpperCase();

    dropZone.hidden = true;
    previewContainer.hidden = false;
    clearImageBtn.hidden = false;
    changeImageBtn.hidden = false;
    checkImageBtn.disabled = false;

    resetResultsPanel(true);
  }

  function formatPercent(probability) {
    return `${(probability * 100).toFixed(1)}%`;
  }

  function applyDecisionStyle(decision) {
    if (decision === "Approved") {
      setResultsBadge("Approved", "badge-verified");
      resultsBanner.className = "alert alert-success";
      return;
    }
    if (decision === "Flagged") {
      setResultsBadge("Flagged", "badge-flagged");
      resultsBanner.className = "alert alert-flagged";
      return;
    }
    setResultsBadge("Manual Review", "badge-ready");
    resultsBanner.className = "alert alert-warning";
  }

  async function checkSelectedImage() {
    if (isChecking) return;

    const activeFile = selectedFile || (imageInput.files && imageInput.files[0]);
    if (!activeFile) {
      resetResultsPanel(false);
      setResultsBadge("No Image Selected", "badge-idle");
      showError("No image selected. Please upload an image before clicking Check Image.");
      return;
    }

    clearError();
    isChecking = true;
    checkImageBtn.disabled = true;
    checkImageBtn.textContent = "Analyzing…";

    const formData = new FormData();
    formData.append("image", activeFile);

    try {
      const response = await fetch("/upload", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();

      if (!response.ok) {
        showError(payload.error || "Could not analyze the uploaded image.");
        return;
      }

      const mod = payload.moderation;
      const decision = mod.decision;
      const labelDisplay = mod.label === "nsfw" ? "NSFW (nsfw)" : "Normal (normal)";

      resultsEmpty.hidden = true;
      resultsContent.hidden = false;
      applyDecisionStyle(decision);

      resultsBannerTitle.textContent = `Local AI Moderation: ${decision}`;
      resultsBannerMessage.textContent =
        payload.message ||
        "Analyzed locally on CPU using Falconsai/nsfw_image_detection (not AWS Rekognition).";

      resultDecision.textContent = decision;
      resultEngine.textContent = payload.engine || "Local AI (Falconsai/nsfw_image_detection)";
      resultLabel.textContent = labelDisplay;
      resultConfidence.textContent = formatPercent(mod.confidence);

      scoreNormal.textContent = formatPercent(mod.scores.normal);
      scoreNsfw.textContent = formatPercent(mod.scores.nsfw);
      resultImageInfo.textContent = `${payload.file.format} • ${payload.file.width} × ${payload.file.height} px`;
    } catch (_err) {
      showError("Network error while communicating with the Flask server.");
    } finally {
      isChecking = false;
      checkImageBtn.disabled = false;
      checkImageBtn.textContent = "Check Image";
    }
  }

  uploadBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    imageInput.click();
  });

  changeImageBtn.addEventListener("click", () => {
    imageInput.click();
  });

  clearImageBtn.addEventListener("click", clearSelection);
  checkImageBtn.addEventListener("click", checkSelectedImage);

  dropZone.addEventListener("click", () => {
    imageInput.click();
  });

  dropZone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      imageInput.click();
    }
  });

  dropZone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropZone.classList.add("drop-zone--dragover");
  });

  dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drop-zone--dragover");
  });

  dropZone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropZone.classList.remove("drop-zone--dragover");
    const [file] = event.dataTransfer.files;
    if (file) {
      handleFileSelection(file);
    }
  });

  imageInput.addEventListener("change", () => {
    const [file] = imageInput.files;
    if (file) {
      handleFileSelection(file);
    }
  });
})();
