import type { Metadata } from "next";
import Link from "next/link";
import { REPO_URL } from "../data/results";

export const metadata: Metadata = {
  title: "How it works · Pneumonia detection",
  description: "The two-stage pipeline, the data, training, in-browser inference, engineering decisions and limitations.",
};

const DECISIONS = [
  [
    "Split by patient, not by image",
    "Some patients have several X-rays. All of one patient's images go to the same split, so the test never contains a child the model has already seen. A leakage check enforces it.",
  ],
  [
    "Same numbers in Python and the browser",
    "Canvas resizing does not match Pillow, which the training code uses. The browser reimplements Pillow's antialiased bilinear resize on raw pixels. On 66 real test JPEGs, Chromium inputs matched Python exactly and probabilities were within 7e-6.",
  ],
  [
    "Browser image metadata is removed first",
    "Python ignores EXIF rotation and colour profiles; browsers may apply them. Both are cut from the file before decoding. Without this, WebKit differed by 20 grey levels on 19 of those 66 images.",
  ],
  [
    "Only approved model files can ship",
    "The deploy check compares both model files with SHA-256 hashes committed to the repository, and refuses anything else, including an untrained stand-in.",
  ],
  [
    "One thread, no special headers",
    "Multi-threaded WebAssembly needs cross-origin isolation headers. The models are small, so inference runs single-threaded and the site stays a plain static export.",
  ],
  [
    "Class order is a contract",
    "Which output index means which class is defined once in Python, stored in each checkpoint's metadata, validated on load, and mirrored in the browser code. A swapped order would fail silently otherwise.",
  ],
];

export default function HowItWorksPage() {
  return (
    <>
      <div className="intro">
        <h1>How it works</h1>
        <p>
          A static website. It downloads two small neural networks once, then does everything on your
          device.
        </p>
      </div>

      <section className="band" aria-labelledby="flow-heading">
        <h2 id="flow-heading">Two stages</h2>
        <ol className="flow">
          <li>
            <strong>Prepare</strong>
            <span>Check the file, resize to 224 × 224, normalise.</span>
          </li>
          <li>
            <strong>Stage 1: pneumonia?</strong>
            <span>Below 0.5 the answer is Normal and it stops here.</span>
          </li>
          <li>
            <strong>Stage 2: which kind?</strong>
            <span>Only for pneumonia: bacterial or viral, whichever scores higher.</span>
          </li>
        </ol>
        <p>
          Why two? In earlier research one three-class model reached only about 74–77% and struggled
          with the viral class, while detecting pneumonia alone was much easier. Splitting the question
          keeps the reliable answer separate from the unreliable one.
        </p>
      </section>

      <section className="band" aria-labelledby="data-heading">
        <h2 id="data-heading">Data</h2>
        <p>
          <strong>5,891 unique chest X-rays</strong> of children aged one to five from Guangzhou, after
          removing exact duplicates. Split about 70 / 15 / 15, grouped by patient.
        </p>
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Split</th>
              <th scope="col">Normal</th>
              <th scope="col">Bacterial</th>
              <th scope="col">Viral</th>
              <th scope="col">Images</th>
              <th scope="col">Patients</th>
            </tr>
          </thead>
          <tbody className="mono">
            <tr><th scope="row">Train</th><td>1,152</td><td>1,931</td><td>1,040</td><td>4,123</td><td>2,186</td></tr>
            <tr><th scope="row">Validation</th><td>248</td><td>413</td><td>223</td><td>884</td><td>482</td></tr>
            <tr><th scope="row">Test</th><td>246</td><td>416</td><td>222</td><td>884</td><td>475</td></tr>
          </tbody>
        </table>
        <p>
          Every one of the 5,891 files matches, by SHA-256, a file in one of two Kaggle copies of the
          same collection:{" "}
          <a href="https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images">labeled-chest-xray-images</a>{" "}
          and{" "}
          <a href="https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia">chest-xray-pneumonia</a>.
          Source: Kermany, Zhang and Goldbaum,{" "}
          <a href="https://data.mendeley.com/datasets/rscbjbr9sj/3">Mendeley Data rscbjbr9sj</a>,{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Images are resized for
          the models.
        </p>
      </section>

      <section className="band" aria-labelledby="training-heading">
        <h2 id="training-heading">Training</h2>
        <dl className="spec">
          <div><dt>Model</dt><dd>MobileNetV2, starting from ImageNet weights, one per stage</dd></div>
          <div><dt>Stage 2 data</dt><dd>Pneumonia images only: 2,971 train, 636 validation, 638 test</dd></div>
          <div><dt>Augmentation</dt><dd>Rotation up to 10°, horizontal flip, 10% brightness and contrast jitter</dd></div>
          <div><dt>Loss</dt><dd>Cross-entropy, weighted for class imbalance</dd></div>
          <div><dt>Optimiser</dt><dd>Adam, learning rate 1e-4, reduced when validation loss stalls; batch 32</dd></div>
          <div><dt>Stopping</dt><dd>Best validation loss; stop after 7 epochs without improvement</dd></div>
          <div><dt>Seed</dt><dd>42</dd></div>
          <div><dt>Hardware</dt><dd>One Tesla T4 on Kaggle</dd></div>
          <div><dt>Export</dt><dd>ONNX (opset 17), 9.7 MiB each, checked against PyTorch on 6 test images</dd></div>
        </dl>
      </section>

      <section className="band" aria-labelledby="browser-heading">
        <h2 id="browser-heading">Inference in your browser</h2>
        <p>
          ONNX Runtime Web runs the models as WebAssembly on your CPU. The first visit downloads about
          34 MiB (about 22 MiB compressed): the runtime and both models, all from this site. There is no
          backend, so there is nowhere for your image to be sent.
        </p>
        <p>
          Safari decodes JPEG slightly differently from Python. Probabilities differed by up to 0.053 on
          the 66 images checked, with no changed decision, but a borderline image could be decided
          differently there.
        </p>
      </section>

      <section className="band" aria-labelledby="decisions-heading">
        <h2 id="decisions-heading">Engineering decisions</h2>
        <dl className="decisions">
          {DECISIONS.map(([title, text]) => (
            <div key={title}>
              <dt>{title}</dt>
              <dd>{text}</dd>
            </div>
          ))}
        </dl>
      </section>

      <section className="band" aria-labelledby="limits-heading">
        <h2 id="limits-heading">Limitations</h2>
        <ul className="limits">
          <li>No external validation: every image comes from the same collection.</li>
          <li>Children aged one to five only. Behaviour on adults is unknown.</li>
          <li>The subtype is wrong in about 1 of 4 pneumonia cases, and one is always named.</li>
          <li>It cannot tell whether an image is a chest X-ray at all. A photo of anything gets an answer.</li>
          <li>Confidence values are not calibrated, and there is no heatmap showing what the model looked at.</li>
          <li>Not a medical device: no clinical validation or regulatory clearance.</li>
        </ul>
      </section>

      <section className="band" aria-labelledby="code-heading">
        <h2 id="code-heading">Code</h2>
        <p>
          Data pipeline, training, export, this site and a FastAPI backend the site does not use are in{" "}
          <a href={REPO_URL}>the GitHub repository</a>. Test results are on the{" "}
          <Link href="/research/">performance page</Link>.
        </p>
      </section>
    </>
  );
}
