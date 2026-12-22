"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import { fileError } from "./lib/image";
import { loadModels, predict } from "./lib/inference";
import type { PredictResponse } from "./lib/types";

const FILE_INPUT_ID = "chest-xray-file";
/**
 * Simple progress bar component.
 */
function ProgressBar({
  value,
  label,
  name = "Prediction progress",
}: {
  value: number;
  label: string;
  name?: string;
}) {
  const boundedValue = Math.min(100, Math.max(0, Math.round(value)));

  return (
    <div
      className="progress"
      role="progressbar"
      aria-label={name}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={boundedValue}
      aria-valuetext={label || "Prediction in progress"}
      aria-live="polite"
      aria-atomic="true"
    >
      <div className="progress-track" aria-hidden="true">
        <div className="progress-fill" style={{ width: `${boundedValue}%` }} />
      </div>
    </div>
  );
}

/**
 * Horizontal confidence bar for one label.
 */
function ConfidenceBar({
  label,
  value,
  color,
  highlight,
}: {
  label: string;
  value: number;
  color: string;
  highlight?: boolean;
}) {
  return (
    <div
      className={`confidence-row ${highlight ? "confidence-row--highlight" : ""}`}
    >
      <span className="confidence-label">{label}</span>
      <div className="confidence-track">
        <div
          className="confidence-fill"
          style={{
            width: `${Math.round(value * 100)}%`,
            backgroundColor: color,
          }}
        />
      </div>
      <span className="confidence-value">{value.toFixed(2)}</span>
    </div>
  );
}

/**
 * Result card shown after a successful prediction.
 */
function ResultCard({ data }: { data: PredictResponse }) {
  const primaryColor =
    data.primary_prediction === "Pneumonia" ? "#dc2626" : "#16a34a";
  const isPneumonia = data.primary_prediction === "Pneumonia";

  return (
    <div className="result-card">
      <div className="result-primary">
        <div className="result-badge" style={{ backgroundColor: primaryColor }}>
          {data.primary_prediction}
        </div>
        <div className="result-confidence">
          <span className="result-confidence-label">Confidence</span>
          <span className="result-confidence-value">
            {(data.primary_confidence * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      {isPneumonia && (
        <div className="result-subtype">
          <span className="result-subtype-label">Subtype</span>
          <span
            className="result-subtype-value"
            style={{
              color:
                data.subtype_prediction === "Uncertain Pneumonia Subtype"
                  ? "#d97706"
                  : "#7c3aed",
            }}
          >
            {data.subtype_prediction}
          </span>
          {data.subtype_confidence !== null && (
            <span className="result-subtype-confidence">
              ({(data.subtype_confidence * 100).toFixed(1)}%)
            </span>
          )}
        </div>
      )}

      <div className="result-section">
        <span className="result-section-title">Probabilities</span>
        <div className="probabilities">
          {(["Normal", "Pneumonia"] as const).map((label) => (
            <ConfidenceBar
              key={label}
              label={label}
              value={data.probabilities[label] ?? 0}
              color={label === "Normal" ? "#16a34a" : "#dc2626"}
              highlight={label === data.primary_prediction}
            />
          ))}
          {isPneumonia && (
            <>
              <ConfidenceBar
                label="Bacterial Pneumonia"
                value={data.probabilities["Bacterial Pneumonia"] ?? 0}
                color="#7c3aed"
                highlight={
                  data.subtype_prediction === "Bacterial Pneumonia"
                }
              />
              <ConfidenceBar
                label="Viral Pneumonia"
                value={data.probabilities["Viral Pneumonia"] ?? 0}
                color="#0891b2"
                highlight={
                  data.subtype_prediction === "Viral Pneumonia"
                }
              />
            </>
          )}
        </div>
      </div>

      <p className="result-caveat">
        <strong>The bacterial/viral subtype is wrong in about 1 of 4 pneumonia
        cases.</strong> These models were tested only on images from the same
        sources as their training images (children aged one to five, one
        hospital), so accuracy on other X-rays is unknown.
      </p>

      <div className="disclaimer">
        <span className="disclaimer-icon">⚠️</span>
        <p>{data.disclaimer}</p>
      </div>
    </div>
  );
}

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [statusMessage, setStatusMessage] = useState(
    "Choose a chest X-ray image to begin."
  );
  const [error, setError] = useState<string | null>(null);
  const [modelsReady, setModelsReady] = useState(false);
  const [modelProgress, setModelProgress] = useState(0);
  const [modelStage, setModelStage] = useState("Downloading the models...");
  const [modelError, setModelError] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const previewUrlRef = useRef<string | null>(null);
  const activeRequestIdRef = useRef(0);
  const loadingRef = useRef(false);
  const fileRef = useRef<File | null>(null);

  /**
   * Revoke the current blob URL when the preview is replaced or the component
   * unmounts, so we never leak object URLs.
   */
  useEffect(() => {
    return () => {
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
        previewUrlRef.current = null;
      }
    };
  }, []);

  const startModels = useCallback(() => {
    loadModels((percent, stage) => {
      setModelProgress(percent);
      setModelStage(stage);
    })
      .then(() => setModelsReady(true))
      .catch((err: unknown) => {
        setModelError(err instanceof Error ? err.message : "Model loading failed");
      });
  }, []);

  useEffect(() => startModels(), [startModels]);

  function retryModels() {
    setModelError(null);
    setModelProgress(0);
    startModels();
  }

  /** Ignore a prediction that finishes after the page is left. */
  useEffect(() => {
    return () => {
      activeRequestIdRef.current++;
    };
  }, []);

  /**
   * Reset the native file input so selecting the same file again fires a new
   * change event after an invalid selection or removal.
   */
  function resetFileInput() {
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  /** Ignore callbacks from a superseded prediction. */
  function cancelActiveRequest() {
    activeRequestIdRef.current += 1;
    loadingRef.current = false;
    setLoading(false);
  }

  function clearSelectedFile() {
    cancelActiveRequest();
    fileRef.current = null;
    setFile(null);
    setResult(null);
    setError(null);
    setProgress(0);
    setProgressLabel("");
    setStatusMessage("No image selected.");

    const current = previewUrlRef.current;
    previewUrlRef.current = null;
    setPreview(null);
    if (current) {
      // Defer revocation so the img element has unloaded the src.
      requestAnimationFrame(() => URL.revokeObjectURL(current));
    }
    resetFileInput();
  }

  /**
   * Apply a file from either the native picker or a real drop event.
   */
  function applySelectedFile(selected: File) {
    if (loadingRef.current) {
      resetFileInput();
      return;
    }

    const validationError = fileError(selected);
    if (validationError) {
      clearSelectedFile();
      setError(validationError);
      setStatusMessage(validationError);
      return;
    }

    cancelActiveRequest();
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
    }

    const nextPreview = URL.createObjectURL(selected);
    previewUrlRef.current = nextPreview;
    fileRef.current = selected;
    setFile(selected);
    setError(null);
    setResult(null);
    setProgress(0);
    setProgressLabel("");
    setPreview(nextPreview);
    setStatusMessage(`Selected ${selected.name}. Review the preview, then analyze the image.`);
  }

  /**
   * Handle file selection from the native file input.
   */
  function onFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0] ?? null;
    if (!selected) {
      return;
    }
    applySelectedFile(selected);
  }

  function onDragEnter(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (
      !loadingRef.current &&
      Array.from(event.dataTransfer.types).includes("Files")
    ) {
      setIsDragging(true);
      setStatusMessage("Release the image to upload it.");
    }
  }

  function onDragOver(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    if (!loadingRef.current) {
      event.dataTransfer.dropEffect = "copy";
    }
  }

  function onDragLeave(event: React.DragEvent<HTMLDivElement>) {
    if (
      event.relatedTarget instanceof Node &&
      event.currentTarget.contains(event.relatedTarget)
    ) {
      return;
    }
    setIsDragging(false);
    if (!loadingRef.current) {
      setStatusMessage(
        fileRef.current
          ? "Image selection unchanged."
          : "Choose a chest X-ray image to begin."
      );
    }
  }

  function onDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    if (loadingRef.current) {
      return;
    }
    const selected = event.dataTransfer.files?.[0];
    if (!selected) {
      setStatusMessage("No image was dropped.");
      return;
    }
    applySelectedFile(selected);
  }

  /**
   * Analyze the selected file in this browser.
   */
  async function onPredict() {
    const selectedFile = fileRef.current;
    if (!selectedFile || loadingRef.current) {
      return;
    }

    cancelActiveRequest();
    const requestId = activeRequestIdRef.current;
    loadingRef.current = true;
    setLoading(true);
    setError(null);
    setProgress(0);
    setProgressLabel("Starting...");
    setStatusMessage("Starting prediction.");

    const onProgress = (value: number, stage: string) => {
      if (requestId !== activeRequestIdRef.current) {
        return;
      }
      setProgress(value);
      setProgressLabel(stage);
      setStatusMessage(stage);
    };

    try {
      const data = await predict(selectedFile, onProgress);
      if (requestId !== activeRequestIdRef.current) {
        return;
      }
      setResult(data);
      setProgress(100);
      setProgressLabel("Complete");
      setStatusMessage("Prediction complete.");
    } catch (err) {
      if (requestId !== activeRequestIdRef.current) {
        return;
      }
      const message = err instanceof Error ? err.message : "Prediction failed";
      setError(message);
      setResult(null);
      setStatusMessage(message);
    } finally {
      if (requestId === activeRequestIdRef.current) {
        loadingRef.current = false;
        setLoading(false);
      }
    }
  }

  /**
   * Remove the current file and preview.
   */
  function onRemove() {
    // clearSelectedFile cancels any in-flight request and resets the
    // prediction UI, so it also supersedes the plain state reset.
    clearSelectedFile();
    setLoading(false);
  }

  return (
    <main className="page">
      <header className="header">
        <h1 className="header-title">
          🫁 Pneumonia Detection
        </h1>
        <p className="header-subtitle">
          Upload a chest X-ray for hierarchical AI analysis.
        </p>
      </header>

      {/* Model download status */}
      <div className="connectivity" role="status" aria-live="polite">
        {modelError ? (
          <div className="connectivity-status connectivity-status--error">
            <span>Models unavailable: {modelError}</span>
            <button type="button" className="retry-button" onClick={retryModels}>
              Retry
            </button>
          </div>
        ) : modelsReady ? (
          <span className="connectivity-status connectivity-status--ok">
            Models ready
          </span>
        ) : (
          <div className="connectivity-status connectivity-status--checking">
            <span>{modelStage}</span>
            <ProgressBar value={modelProgress} label={modelStage} name="Model download" />
          </div>
        )}
      </div>

      {/* Upload area */}
      <section className="upload-section" aria-labelledby="upload-heading">
        <h2 id="upload-heading" className="visually-hidden">
          Upload a chest X-ray
        </h2>
        <div
          className={`dropzone ${file ? "dropzone--filled" : ""} ${isDragging ? "dropzone--dragging" : ""}`}
          onDragEnter={onDragEnter}
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          aria-disabled={loading}
        >
          <label className="dropzone-label" htmlFor={FILE_INPUT_ID}>
            {preview ? (
              /* Native <img> is intentional for local blob URL previews. */
              /* eslint-disable-next-line @next/next/no-img-element */
              <img
                className="preview-image"
                src={preview}
                alt="Uploaded X-ray preview"
              />
            ) : (
              <>
                <span
                  className="dropzone-icon"
                  aria-hidden="true"
                >
                  📤
                </span>
                <span className="dropzone-text">
                  {loading
                    ? "Analyzing selected image..."
                    : "Choose or drop a chest X-ray image here"}
                </span>
                <span className="dropzone-hint">
                  JPG, JPEG, or PNG — up to 10 MB
                </span>
              </>
            )}
          </label>
          <input
            ref={fileInputRef}
            id={FILE_INPUT_ID}
            type="file"
            accept="image/jpeg,image/png,image/jpg"
            onChange={onFileChange}
            className="file-input"
            disabled={loading}
            aria-label="Chest X-ray image"
            aria-busy={loading}
            aria-describedby="upload-help upload-privacy"
          />
          <span id="upload-help" className="visually-hidden">
            Use the file picker or drag and drop. Supported formats are JPG, JPEG,
            and PNG, with a maximum size of 10 megabytes.
          </span>
          {preview && (
            <button
              className="remove-button"
              onClick={onRemove}
              type="button"
              disabled={loading}
              aria-label="Remove selected image"
            >
              Remove
            </button>
          )}
        </div>

        <div
          id="upload-status"
          className="visually-hidden"
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          {statusMessage}
        </div>
        {error && (
          <div
            className="error-banner"
            role="alert"
            aria-live="assertive"
          >
            {error}
          </div>
        )}

        {file && !loading && !result && (
          <button
            className="predict-button"
            onClick={onPredict}
            disabled={!modelsReady}
            aria-describedby="upload-status"
          >
            Analyze Image
          </button>
        )}

        {loading && (
          <>
            <button
              className="predict-button predict-button--disabled"
              type="button"
              disabled
            >
              Analyzing...
            </button>
            <ProgressBar
              value={progress}
              label={progressLabel || statusMessage || "Processing image..."}
            />
          </>
        )}

        <aside
          id="upload-privacy"
          className="privacy-notice"
          aria-label="Privacy"
        >
          <h2 className="privacy-title">Privacy</h2>
          <p>
            Your image stays on this device. Both models are downloaded to your
            browser and run there; the image and the result are never uploaded or
            stored. This is a research demo, not a medical device: do not use it
            for clinical decisions, and avoid patient-identifiable images.
          </p>
        </aside>
      </section>

      {/* Result */}
      {result && <ResultCard data={result} />}

      <aside className="privacy-notice" aria-label="Model accuracy">
        <h2 className="privacy-title">How accurate are these models?</h2>
        <p>
          On 884 test images: pneumonia detection 97.40% accurate (sensitivity
          98.90%, specificity 93.50%); bacterial vs viral subtype 77.12%; both
          stages together 81.11%. The subtype is wrong in about 1 of 4
          pneumonia cases, and testing used only images from the same sources
          as training.
        </p>
        <p>
          Trained on chest X-rays by Kermany, Zhang and Goldbaum,{" "}
          <a href="https://data.mendeley.com/datasets/rscbjbr9sj/3">Mendeley Data</a>,{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
        </p>
      </aside>

      {/* Footer */}
      <footer className="footer">
        <div className="footer-inner">
          <p>
            Powered by a hierarchical classification pipeline: Normal vs Pneumonia,
            then Bacterial vs Viral subtype.
          </p>
          <Link href="/research" className="footer-link">
            View research results
          </Link>
        </div>
      </footer>
    </main>
  );
}
