/** A probability for display. It never claims certainty: no "100.0%" or "0.0%". */
export function percent(probability: number): string {
  const text = (probability * 100).toFixed(1);
  if (text === "100.0") return "over 99.9%";
  if (text === "0.0") return "under 0.1%";
  return `${text}%`;
}
