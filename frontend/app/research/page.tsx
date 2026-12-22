import type { Metadata } from "next";
import Link from "next/link";
import { AccuracyPlot, Confusion, LossCurves } from "../charts";
import metrics from "../data/metrics.json";
import { BINARY, STAGES, SUBTYPE, THREE_CLASS, THREE_CLASS_MACRO_AUC, type Value } from "../data/results";
import training from "../data/training.json";

export const metadata: Metadata = {
  title: "Performance · Pneumonia detection",
  description: "Test results of the two models this site runs: intervals, confusion matrices, baselines and training curves.",
};

function Cell({ v, digits = 2, unit = "%" }: { v: Value; digits?: number; unit?: string }) {
  return (
    <td className="mono">
      {v.value.toFixed(digits)}
      {unit}
      <small>
        {v.low.toFixed(digits)}–{v.high.toFixed(digits)}
      </small>
      {v.count && <small>{v.count}</small>}
    </td>
  );
}

export default function PerformancePage() {
  return (
    <>
      <div className="intro">
        <h1>Performance</h1>
        <p>
          Two MobileNetV2 models, tested at a 0.5 threshold on <strong>884 test images</strong> from
          patients not used in training. The test split was read once for these numbers; nothing was
          tuned on it.
        </p>
      </div>

      <section className="band" aria-labelledby="baseline-heading">
        <h2 id="baseline-heading">Is it better than guessing?</h2>
        <p>
          Yes. Accuracy is the share of test images answered correctly. A “model” that always gives the
          most common answer already scores well on unbalanced data, so that is the bar to beat.
        </p>
        <AccuracyPlot stages={STAGES} />
      </section>

      <section className="band" aria-labelledby="metrics-heading">
        <h2 id="metrics-heading">The two stages</h2>
        <p>Under each value: its 95% interval, then the counts behind it.</p>
        <table className="table table--metrics">
          <thead>
            <tr>
              <th scope="col">Measure</th>
              <th scope="col">Normal or pneumonia</th>
              <th scope="col">Bacterial or viral</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Accuracy</th>
              <Cell v={STAGES[0].accuracy} />
              <Cell v={STAGES[1].accuracy} />
            </tr>
            <tr>
              <th scope="row">Sensitivity</th>
              <Cell v={BINARY.sensitivity} />
              <Cell v={SUBTYPE.sensitivity} />
            </tr>
            <tr>
              <th scope="row">Specificity</th>
              <Cell v={BINARY.specificity} />
              <Cell v={SUBTYPE.specificity} />
            </tr>
            <tr>
              <th scope="row">AUC</th>
              <Cell v={BINARY.auc} digits={4} unit="" />
              <Cell v={SUBTYPE.auc} digits={4} unit="" />
            </tr>
          </tbody>
        </table>
        <dl className="glossary">
          <div>
            <dt>Sensitivity</dt>
            <dd>
              Of the images that do have the thing, how many the model found. Stage 1: pneumonia images
              flagged. Stage 2: viral images called viral.
            </dd>
          </div>
          <div>
            <dt>Specificity</dt>
            <dd>
              Of the images that do not, how many it left alone. Stage 1: normal images called normal.
              Stage 2: bacterial images called bacterial.
            </dd>
          </div>
          <div>
            <dt>AUC</dt>
            <dd>
              Pick one image of each kind at random: the chance the model scores the right one higher.
              0.5 is a coin toss, 1 is perfect. There is no ROC curve here because per-image scores
              were not saved.
            </dd>
          </div>
          <div>
            <dt>95% interval</dt>
            <dd>
              The range the true value plausibly lies in, given this test size. Some patients have
              several images, so the real intervals are probably wider.
            </dd>
          </div>
        </dl>
      </section>

      <section className="band" aria-labelledby="matrix-heading">
        <h2 id="matrix-heading">Where it goes wrong</h2>
        <p>
          Rows are the true class, columns the model&apos;s answer. Outlined cells are correct. Stage 1
          misses 7 of 638 pneumonia images and raises 16 false alarms on 246 normal ones.
        </p>
        <div className="matrices">
          <Confusion caption="Stage 1" labels={["Normal", "Pneumonia"]} matrix={metrics.binary.confusion_matrix} />
          <Confusion caption="Stage 2" labels={["Bacterial", "Viral"]} matrix={metrics.subtype.confusion_matrix} />
          <Confusion
            caption="Both stages"
            labels={["Normal", "Bacterial", "Viral"]}
            matrix={metrics.end_to_end.confusion_matrix}
          />
        </div>
        <p>
          All 16 false alarms are called viral. At a 0.5 threshold between two classes, one of them
          always wins, so the app never answers “unsure” about the subtype.
        </p>
      </section>

      <section className="band" aria-labelledby="class-heading">
        <h2 id="class-heading">Both stages, class by class</h2>
        <table className="table table--metrics">
          <thead>
            <tr>
              <th scope="col">True class</th>
              <th scope="col">Sensitivity</th>
              <th scope="col">Specificity</th>
            </tr>
          </thead>
          <tbody>
            {THREE_CLASS.map((row) => (
              <tr key={row.name}>
                <th scope="row">{row.name}</th>
                <Cell v={row.sensitivity} />
                <Cell v={row.specificity} />
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          Macro one-vs-rest AUC across the three classes: <span className="mono">{THREE_CLASS_MACRO_AUC}</span>{" "}
          (no interval can be derived from the counts).
        </p>
      </section>

      <section className="band" aria-labelledby="curves-heading">
        <h2 id="curves-heading">Training curves</h2>
        <p>
          Loss is the error the model is trained to reduce; lower is better. Training stopped after
          seven epochs without improvement on validation images, and the best epoch was kept. After
          it, training loss keeps falling while validation loss does not: the model is memorising. This
          is mild in stage 1 and clear in stage 2.
        </p>
        <div className="curve-pair">
          <LossCurves title="Stage 1, normal or pneumonia" {...training.binary} />
          <LossCurves title="Stage 2, bacterial or viral" {...training.subtype} />
        </div>
      </section>

      <section className="band" aria-labelledby="earlier-heading">
        <h2 id="earlier-heading">Earlier research (not these models)</h2>
        <p>
          Earlier experiments, with a different split and protocol, reported about 74–77% accuracy for
          one three-class model, 93.78% for pneumonia detection and 75.67% for the subtype. They are not
          directly comparable with the figures above. The weak three-class result is why the site uses
          two stages. <Link href="/how-it-works/">How it works</Link>.
        </p>
      </section>
    </>
  );
}
