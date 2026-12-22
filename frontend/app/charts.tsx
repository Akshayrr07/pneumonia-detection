/** Server-rendered charts: no chart library and no client JavaScript. */
import type { Stage } from "./data/results";

const AXIS_MIN = 40;
const TICKS = [40, 50, 60, 70, 80, 90, 100];
const at = (percent: number) => `${((percent - AXIS_MIN) / (100 - AXIS_MIN)) * 100}%`;

/** Accuracy with its 95% interval, against always guessing the commonest class. */
export function AccuracyPlot({ stages }: { stages: Stage[] }) {
  return (
    <figure className="figure">
      <ul className="plot">
        {stages.map(({ name, question, accuracy, baseline }) => (
          <li key={name} className="plot-row">
            <p className="plot-label">
              <strong>{question}</strong>
              <span className="mono">
                {accuracy.value.toFixed(2)}%{" "}
                <span className="quiet">
                  ({accuracy.low.toFixed(2)}–{accuracy.high.toFixed(2)}), guessing {baseline.value.toFixed(2)}%
                </span>
              </span>
            </p>
            <div className="plot-track" aria-hidden="true">
              {TICKS.map((tick) => (
                <i key={tick} className="plot-grid" style={{ left: at(tick) }} />
              ))}
              <i className="plot-baseline" style={{ left: at(baseline.value) }} />
              <i
                className="plot-interval"
                style={{ left: at(accuracy.low), width: `calc(${at(accuracy.high)} - ${at(accuracy.low)})` }}
              />
              <i className="plot-dot" style={{ left: at(accuracy.value) }} />
            </div>
          </li>
        ))}
      </ul>
      <div className="plot-axis mono" aria-hidden="true">
        {TICKS.map((tick) => (
          <span key={tick} style={{ left: at(tick) }}>
            {tick}
          </span>
        ))}
      </div>
      <figcaption>
        <span className="key key--dot" /> Measured accuracy (%) <span className="key key--interval" /> 95% interval{" "}
        <span className="key key--baseline" /> Always answering the most common class. The axis starts at {AXIS_MIN}%.
      </figcaption>
    </figure>
  );
}

/** Confusion matrix as a real table; shade is the share of each true-class row. */
export function Confusion({ caption, labels, matrix }: { caption: string; labels: string[]; matrix: number[][] }) {
  return (
    <table className="matrix">
      <caption>{caption}</caption>
      <thead>
        <tr>
          <th scope="col">
            <span className="quiet">True ↓ Predicted →</span>
          </th>
          {labels.map((label) => (
            <th key={label} scope="col">
              {label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0);
          return (
            <tr key={labels[i]}>
              <th scope="row">{labels[i]}</th>
              {row.map((count, j) => {
                const share = count / total;
                return (
                  <td
                    key={labels[j]}
                    className={`mono ${i === j ? "matrix-right" : ""} ${share > 0.5 ? "matrix-dark" : ""}`}
                    style={{ "--share": `${Math.round(share * 100)}%` } as React.CSSProperties}
                  >
                    <b>{count}</b>
                    <small>{(share * 100).toFixed(1)}%</small>
                  </td>
                );
              })}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

type Epoch = { trainLoss: number; valLoss: number; trainAcc: number; valAcc: number };

const W = 360;
const H = 220;
const LEFT = 40;
const RIGHT = 10;
const TOP = 12;
const BOTTOM = 36;

/** Train and validation loss by epoch. Hover a column for values; the table below has them all. */
export function LossCurves({ title, chosenEpoch, epochs }: { title: string; chosenEpoch: number; epochs: Epoch[] }) {
  const top = Math.ceil(Math.max(...epochs.flatMap((e) => [e.trainLoss, e.valLoss])) * 10) / 10;
  const step = (W - LEFT - RIGHT) / (epochs.length - 1);
  const x = (i: number) => LEFT + i * step;
  const y = (v: number) => TOP + (1 - v / top) * (H - TOP - BOTTOM);
  const line = (key: "trainLoss" | "valLoss") => epochs.map((e, i) => `${x(i)},${y(e[key])}`).join(" ");
  const last = epochs.length - 1;

  return (
    <figure className="figure curves">
      <figcaption>
        <strong>{title}</strong>
        <span className="legend">
          <span className="key key--train" /> Training loss <span className="key key--val" /> Validation loss
        </span>
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        role="img"
        aria-label={`${title}: training loss fell from ${epochs[0].trainLoss} to ${epochs[last].trainLoss}. Validation loss was lowest at epoch ${chosenEpoch} (${epochs[chosenEpoch - 1].valLoss}), the model that was kept, and ended at ${epochs[last].valLoss}.`}
      >
        {[0, 0.5, 1].map((f) => (
          <g key={f}>
            <line className="gridline" x1={LEFT} x2={W - RIGHT} y1={y(top * f)} y2={y(top * f)} />
            <text x={LEFT - 6} y={y(top * f) + 4} textAnchor="end">
              {(top * f).toFixed(2)}
            </text>
          </g>
        ))}
        <line className="chosen" x1={x(chosenEpoch - 1)} x2={x(chosenEpoch - 1)} y1={TOP} y2={H - BOTTOM} />
        <text x={x(chosenEpoch - 1) + 5} y={TOP + 9}>
          kept: epoch {chosenEpoch}
        </text>
        <polyline className="series series--train" points={line("trainLoss")} />
        <polyline className="series series--val" points={line("valLoss")} />
        {epochs.map((e, i) => (
          <g key={i} className="hover">
            <rect x={x(i) - step / 2} y={TOP} width={step} height={H - TOP - BOTTOM} />
            <circle className="dot--train" cx={x(i)} cy={y(e.trainLoss)} r="4" />
            <circle className="dot--val" cx={x(i)} cy={y(e.valLoss)} r="4" />
            <text className="readout" x={LEFT} y={H - 4}>
              epoch {i + 1}: train {e.trainLoss.toFixed(3)}, validation {e.valLoss.toFixed(3)}
            </text>
          </g>
        ))}
        {epochs.map((_, i) =>
          i % 2 === 0 ? (
            <text key={i} x={x(i)} y={H - BOTTOM + 14} textAnchor="middle">
              {i + 1}
            </text>
          ) : null
        )}
      </svg>
      <details>
        <summary>All epochs as a table</summary>
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Epoch</th>
              <th scope="col">Train loss</th>
              <th scope="col">Val loss</th>
              <th scope="col">Train acc.</th>
              <th scope="col">Val acc.</th>
            </tr>
          </thead>
          <tbody className="mono">
            {epochs.map((e, i) => (
              <tr key={i}>
                <th scope="row">
                  {i + 1}
                  {i + 1 === chosenEpoch ? " (kept)" : ""}
                </th>
                <td>{e.trainLoss.toFixed(3)}</td>
                <td>{e.valLoss.toFixed(3)}</td>
                <td>{(e.trainAcc * 100).toFixed(1)}%</td>
                <td>{(e.valAcc * 100).toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
