"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";
import samples from "../public/samples/samples.json";
import { percent } from "./lib/format";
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

/** One stage's two probabilities. */
function Scores({ title, labels, data }: { title: string; labels: string[]; data: PredictResponse }) {
  return (
    <div className="scores">
      <p className="scores-title">{title}</p>
      <dl>
        {labels.map((label) => {
          const value = data.probabilities[label] ?? 0;
          return (
            <div key={label} className="score">
              <dt>{label}</dt>
              <dd className="mono">{percent(value)}</dd>
              <dd className="score-bar" aria-hidden="true">
                <i style={{ width: `${(value * 100).toFixed(1)}%` }} />
              </dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}

/** The report shown after a prediction. `truth` is set for the sample images only. */
function ResultCard({ data, truth }: { data: PredictResponse; truth: string | null }) {
  const isPneumonia = data.primary_prediction === "Pneumonia";
  const answer = data.subtype_prediction ?? data.primary_prediction;

  return (
    <div className="result-card">
      <p className="field">Result</p>
      <p className={`result-badge ${isPneumonia ? "result-badge--found" : ""}`}>
        {data.primary_prediction}
      </p>
      <p className="result-confidence">
        <span className="mono result-confidence-value">
          {percent(data.primary_confidence)}
        </span>{" "}
        model confidence (not calibrated)
      </p>

      {truth && (
        <p className={`truth ${truth === answer ? "" : "truth--wrong"}`}>
          The dataset labels this image <strong>{truth}</strong>.{" "}
          {truth === answer ? "The model agrees." : "The model is wrong here."}
        </p>
      )}

      {isPneumonia && (
        <div className="result-subtype">
          <p>
            <span className="field">Subtype</span>{" "}
            <strong className="result-subtype-value">{data.subtype_prediction}</strong>{" "}
            {data.subtype_confidence !== null && (
              <span className="mono result-subtype-confidence">
                {percent(data.subtype_confidence)}
              </span>
            )}
          </p>
          <p>
            <strong>The bacterial/viral subtype is wrong in about 1 of 4 pneumonia cases.</strong>
          </p>
        </div>
      )}

      <Scores title="Stage 1" labels={["Normal", "Pneumonia"]} data={data} />
      {isPneumonia ? (
        <Scores title="Stage 2" labels={["Bacterial Pneumonia", "Viral Pneumonia"]} data={data} />
      ) : (
        <p className="quiet small">Stage 2 (bacterial or viral) runs only when stage 1 finds pneumonia.</p>
      )}

      <div className="disclaimer">
        <p>{data.disclaimer}</p>
        <p>
          These models were tested only on images from the same sources as their training images
          (children aged one to five, one hospital), so accuracy on other X-rays is unknown.
        </p>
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
  const [sample, setSample] = useState<(typeof samples)[number] | null>(null);
  const reportRef = useRef<HTMLDivElement>(null);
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

  // On narrow screens the report sits below the film; bring it into view.
  useEffect(() => {
    if (result) reportRef.current?.scrollIntoView({ block: "nearest" });
  }, [result]);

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
    setSample(null);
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
    setSample(null);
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

  /** Load a test-split sample through the same path as a chosen file, then analyze it. */
  async function onSample(chosen: (typeof samples)[number]) {
    // Drop the old result at once and reset the input, so the same own file can be picked again.
    clearSelectedFile();
    const requestId = activeRequestIdRef.current;
    const name = `${chosen.id}.jpeg`;
    try {
      const response = await fetch(`/samples/${name}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      if (requestId !== activeRequestIdRef.current) return;
      applySelectedFile(new File([blob], name, { type: "image/jpeg" }));
      setSample(chosen);
      await onPredict();
    } catch {
      if (requestId !== activeRequestIdRef.current) return;
      clearSelectedFile();
      setError("The sample image could not be loaded.");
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
    <>
      <div className="intro">
        <h1>Check a chest X-ray for pneumonia with two small neural networks</h1>
        <p>
          Your image stays on this device.{" "}
          <span className="wide-only">
            Both models are downloaded to your browser and run there; the image and the result are
            never uploaded or stored.
          </span>{" "}
          This is a research demo<span className="wide-only"> trained on X-rays of young children</span>,
          not a medical device.
        </p>
      </div>

      <section className="analyser" aria-labelledby="analyser-heading">
        <h2 id="analyser-heading" className="visually-hidden">
          Analyzer
        </h2>

        <div className="viewer">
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
                <img className="preview-image" src={preview} alt="Selected chest X-ray" />
              ) : (
                <>
                  <span className="dropzone-text">Choose or drop a chest X-ray</span>
                  <span className="dropzone-hint">JPG or PNG, up to 10 MB. It is not uploaded.</span>
                  <span className="dropzone-hint">Avoid patient-identifiable images.</span>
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
              aria-describedby="upload-help"
            />
            <span id="upload-help" className="visually-hidden">
              Use the file picker or drag and drop. Supported formats are JPG, JPEG, and PNG, with a
              maximum size of 10 megabytes.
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

          <div className="samples">
            <h3 id="samples-heading">No X-ray to hand? Try one from the test set</h3>
            <ul aria-labelledby="samples-heading">
              {samples.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => onSample(item)}
                    disabled={!modelsReady || loading}
                    aria-pressed={sample?.id === item.id}
                  >
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img src={`/samples/${item.id}.thumb.jpeg`} alt="" width={120} height={90} />
                    <span>
                      <span className="visually-hidden">Analyze sample {item.id}, labelled </span>
                      {item.label.replace(" Pneumonia", "")}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
            <p className="quiet small">
              The label under each is the dataset&apos;s. Picked by a fixed rule before any
              prediction: the two test images per class with the lowest file hash. Metadata removed.
              From Kermany, Zhang and Goldbaum,{" "}
              <a href="https://data.mendeley.com/datasets/rscbjbr9sj/3">Mendeley Data</a>,{" "}
              <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>.
            </p>
          </div>
        </div>

        <div className="report" ref={reportRef}>
          {/* Model download status */}
          <div className="connectivity" role="status" aria-live="polite">
            {modelError ? (
              <div className="connectivity-status connectivity-status--error">
                <span>Models unavailable: {modelError}</span>
                <button type="button" className="button button--quiet" onClick={retryModels}>
                  Retry
                </button>
              </div>
            ) : modelsReady ? (
              <span className="connectivity-status connectivity-status--ok">
                Models ready, running on this device
              </span>
            ) : (
              <div className="connectivity-status connectivity-status--checking">
                <span>
                  {modelStage} <span className="mono">{modelProgress}%</span>
                </span>
                <ProgressBar value={modelProgress} label={modelStage} name="Model download" />
              </div>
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
            <div className="error-banner" role="alert" aria-live="assertive">
              {error}
            </div>
          )}

          {!result && !loading && (
            <div className="report-empty">
              <p className="field">Result</p>
              <p className="quiet">
                {file
                  ? modelsReady
                    ? "Image selected. Analyze it to see the result."
                    : "Image selected. Waiting for the models to finish loading."
                  : "Nothing analyzed yet. Choose an image or a sample."}
              </p>
              <button
                type="button"
                className="button"
                onClick={onPredict}
                disabled={!modelsReady}
                hidden={!file}
                aria-describedby="upload-status"
              >
                Analyze image
              </button>
              {/* A blank report, so the panel shows what an analysis returns. */}
              <dl className="blank" aria-hidden="true">
                {["Normal or pneumonia", "Model confidence", "Bacterial or viral, if pneumonia"].map(
                  (field) => (
                    <div key={field}>
                      <dt>{field}</dt>
                      <dd>—</dd>
                    </div>
                  )
                )}
              </dl>
            </div>
          )}

          {loading && (
            <div className="report-empty">
              <p className="field">Result</p>
              <p>Analyzing…</p>
              <ProgressBar
                value={progress}
                label={progressLabel || statusMessage || "Processing image..."}
              />
            </div>
          )}

          {result && <ResultCard data={result} truth={sample?.label ?? null} />}
        </div>
      </section>

      <section className="band" aria-labelledby="accuracy-heading">
        <h2 id="accuracy-heading">How accurate is it?</h2>
        <p className="lede">
          Measured once on 884 test images from patients the models did not train on.
        </p>
        <dl className="figures">
          <div>
            <dt>Finds pneumonia or normal</dt>
            <dd className="big mono">97.40%</dd>
            <dd>
              accuracy. It caught 98.90% of pneumonia images (sensitivity) and cleared 93.50% of normal
              ones (specificity). Always guessing “pneumonia” would score 72.17%.
            </dd>
          </div>
          <div>
            <dt>Names bacterial or viral</dt>
            <dd className="big big--weak mono">77.12%</dd>
            <dd>
              accuracy, so the subtype is wrong in about 1 of 4 pneumonia cases. Always guessing
              “bacterial” would score 65.20%.
            </dd>
          </div>
          <div>
            <dt>Both stages together</dt>
            <dd className="big mono">81.11%</dd>
            <dd>of images get the right one of three answers.</dd>
          </div>
        </dl>
        <p>
          The test images come from the same sources as the training images, so none of this shows how
          the models do on other hospitals, machines or ages.{" "}
          <Link href="/research/">See intervals, confusion matrices and training curves</Link> or{" "}
          <Link href="/how-it-works/">read how it was built</Link>.
        </p>
      </section>
    </>
  );
}
