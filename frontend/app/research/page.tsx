import Link from "next/link";

/** Small table with a row header column. */
function ResultsTable({
  caption,
  head,
  rows,
}: {
  caption: string;
  head: string[];
  rows: string[][];
}) {
  return (
    <table className="results-table">
      <caption>{caption}</caption>
      <thead>
        <tr>
          {head.map((cell) => (
            <th key={cell} scope="col">
              {cell}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([name, ...cells]) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            {cells.map((cell, index) => (
              <td key={index}>{cell}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/**
 * Horizontal flow step for the hierarchical explainer.
 */
function FlowStep({
  number,
  title,
  description,
  color,
}: {
  number: string;
  title: string;
  description: string;
  color: string;
}) {
  return (
    <div className="flow-step">
      <div className="flow-step-badge" style={{ backgroundColor: color }}>
        {number}
      </div>
      <div className="flow-step-body">
        <div className="flow-step-title">{title}</div>
        <div className="flow-step-desc">{description}</div>
      </div>
    </div>
  );
}

export default function ResearchPage() {
  return (
    <main className="page">
      <header className="page-header">
        <div className="page-header-inner">
          <h1 className="page-title">Research Results</h1>
          <p className="page-subtitle">
            Test results of the models this site runs, and the earlier research behind them.
          </p>
          <Link href="/" className="back-link">
            ← Back to detection
          </Link>
        </div>
      </header>

      {/* Shipped models */}
      <section className="section">
        <h2 className="section-title">Models on this site</h2>
        <p className="section-text">
          Two MobileNetV2 models, tested at a 0.5 threshold on{" "}
          <strong>884 test images</strong> from patients not used in training.
        </p>
        <ResultsTable
          caption="Test results"
          head={["Stage", "Accuracy", "Sensitivity", "Specificity"]}
          rows={[
            ["Pneumonia detection", "97.40%", "98.90%", "93.50%"],
            ["Subtype (positive = viral)", "77.12%", "77.93%", "76.68%"],
            ["Both stages, three classes", "81.11%", "—", "—"],
          ]}
        />
        <ResultsTable
          caption="Confusion matrix, both stages (rows: true class)"
          head={["True class", "Normal", "Bacterial", "Viral"]}
          rows={[
            ["Normal", "230", "0", "16"],
            ["Bacterial", "5", "316", "95"],
            ["Viral", "2", "49", "171"],
          ]}
        />
        <p className="section-text">
          The bacterial/viral subtype is wrong in about{" "}
          <strong>1 of 4 pneumonia cases</strong>. The models were tested only on
          images from the same sources as their training images, so nothing here
          shows how they perform on other hospitals, machines or ages.
        </p>
      </section>

      {/* Dataset summary */}
      <section className="section">
        <h2 className="section-title">Dataset</h2>
        <p className="section-text">
          <strong>5,891 unique chest X-rays</strong>, split 70% training, 15%
          validation and 15% test, grouped by patient. All 5,891 match by SHA-256
          a file in two Kaggle copies of the same collection:{" "}
          <a href="https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images">labeled-chest-xray-images</a> and{" "}
          <a href="https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia">chest-xray-pneumonia</a>. The images are from children
          aged one to five in Guangzhou.
        </p>
        <p className="section-text">
          Source: Kermany, Zhang and Goldbaum,{" "}
          <a href="https://data.mendeley.com/datasets/rscbjbr9sj/3">Mendeley Data rscbjbr9sj</a>, licensed{" "}
          <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Exact duplicates were removed and images
          are resized for the models.
        </p>
      </section>

      {/* Earlier research */}
      <section className="section">
        <h2 className="section-title">Earlier research (not these models)</h2>
        <p className="section-text">
          Earlier experiments, with a different split and protocol, reported
          about 74–77% accuracy for one three-class model, 93.78% for pneumonia
          detection and 75.67% for the subtype.
        </p>
      </section>

      {/* Why hierarchical */}
      <section className="section">
        <h2 className="section-title">Why Hierarchical Classification?</h2>
        <p className="section-text">
          In earlier research a single three-class classifier struggled,
          especially with the viral class, while pneumonia detection alone was
          much stronger. The models on this site keep that two-stage design:
          first decide whether pneumonia is present, then classify the subtype
          only when needed.
        </p>
        <div className="flow">
          <FlowStep
            number="1"
            title="Detect pneumonia presence"
            description="A binary classifier decides Normal vs Pneumonia. This stage is the most reliable in the pipeline."
            color="var(--accent)"
          />
          <div className="flow-arrow" aria-hidden="true">→</div>
          <FlowStep
            number="2"
            title="Classify subtype when pneumonia is present"
            description="Only if the image is classified as pneumonia does the subtype classifier run, choosing between Bacterial and Viral Pneumonia."
            color="var(--bacterial)"
          />
          <div className="flow-arrow" aria-hidden="true">→</div>
          <FlowStep
            number="3"
            title="Return unified result"
            description="The final response includes the primary prediction, subtype prediction when applicable, confidence scores, and a medical disclaimer."
            color="var(--normal)"
          />
        </div>
      </section>

      {/* Limitations */}
      <section className="section section--limitations">
        <h2 className="section-title">Limitations</h2>
        <ul className="limitations-list">
          <li>No external validation: all images come from the same sources.</li>
          <li>Children aged one to five only.</li>
          <li>The subtype is often wrong, and one is always named.</li>
          <li>The project is not a certified medical diagnostic system.</li>
        </ul>
      </section>
    </main>
  );
}
