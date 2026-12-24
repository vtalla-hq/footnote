/**
 * Saved output from the 150-question eval, copied from
 * results/20261125-093854_gen_dense_rerank_256_top5.json. Don't edit the wording. (Thin spaces are plain here, and the
 * INSUFFICIENT_CONTEXT prefix is left off, as the page does for live refusals.)
 */
export const RESULTS_FILE = "results/20261125-093854_gen_dense_rerank_256_top5.json";

/** financebench_id_01858, verdict "correct" */
export const EXAMPLE = {
  question: "Does 3M maintain a stable trend of dividend distribution?",
  answer:
    "Yes. 3M has shown a stable, upward‑trending dividend record, declaring a first‑quarter dividend of $1.44 per share in 2019 – the 61st consecutive year of dividend increases [3M_2018_10K::p0026::00].  By 2023 the company announced a $1.50 per‑share first‑quarter dividend, marking the 65th consecutive year of increases [3M_2023Q2_10Q::p0073::03] (also noted in the 2022 filing) [3M_2022_10K::p0026::02].",
  notes: {
    "3M_2018_10K::p0026::00": { title: "3M 10-K, FY2018", page: "Page 26" },
    "3M_2023Q2_10Q::p0073::03": { title: "3M 10-Q, Q2 2023", page: "Page 73" },
    "3M_2022_10K::p0026::02": { title: "3M 10-K, FY2022", page: "Page 26" },
  } as Record<string, { title: string; page: string }>,
};

/** Same run, status "refused" */
export const REFUSAL = {
  question: "Which debt securities are registered to trade on a national securities exchange under 3M's name as of Q2 of 2023?",
  answer:
    "The provided filings do not list the specific debt securities registered to trade on a national securities exchange as of Q2 2023.",
};

/** Same run, generation.aggregate */
export const TALLY = [
  { key: "right", label: "Exactly right", n: 54 },
  { key: "partly", label: "Partly right", n: 4 },
  { key: "wrong", label: "Wrong", n: 21 },
  { key: "refused", label: "Refused to answer", n: 71 },
];
