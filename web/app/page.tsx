"use client";

import { Fragment, useEffect, useRef, useState } from "react";

type Chunk = {
  chunk_id: string;
  doc_name: string;
  company: string;
  doc_type: string;
  fiscal_year: number | null;
  pages: number[];
  section: string | null;
  chunk_type: string;
  score: number;
  text: string;
  cited: boolean;
};

type Result = {
  question: string;
  answer: string;
  status: "answered" | "refused" | "refused_invalid_citations";
  model: string;
  fallback_reason: string | null;
  company: string | null;
  companies: string[];
  citations: Omit<Chunk, "section" | "chunk_type" | "score" | "text" | "cited">[];
  chunks: Chunk[];
  attempts: number;
  latency_ms: { retrieval: number; generation: number };
};

const REPO = "https://github.com/vtalla-hq/footnote";

const EXAMPLES = [
  { company: "Best Buy", q: "What is Best Buy's FY2023 inventory amount in USD millions?" },
  { company: "3M", q: "What is the FY2018 capital expenditure amount (in USD millions) for 3M?" },
  { company: "PepsiCo", q: "What are the geographies that Pepsico primarily operates in as of FY2022?" },
  { company: "AMD", q: "Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22?" },
];

const STEPS = ["Searching 84 filings", "Reading the closest passages", "Writing an answer with footnotes"];

const CITE_RE = /\[([^\[\]]*::p\d{4}::\d{2}[^\[\]]*)\]|【([^【】]*::p\d{4}::\d{2}[^【】]*)】/g;
const ID_RE = /[A-Za-z0-9_.&-]+::p\d{4}::\d{2}/g;
const FIG_RE = /\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+\.\d+|\$?\d{3,}/g;

const anchor = (id: string) => `n-${id.replace(/[^A-Za-z0-9]+/g, "-")}`;
const pages = (p: number[]) => (p.length === 1 ? `page ${p[0]}` : `pages ${p[0]}–${p[p.length - 1]}`);
const docLabel = (c: { company: string; doc_type: string; fiscal_year: number | null }) =>
  `${c.company} ${c.doc_type}${c.fiscal_year ? `, FY${c.fiscal_year}` : ""}`;

/** Figures quoted in the answer (e.g. "5,140"), so the same figures can be marked in the evidence. */
function answerFigures(answer: string): string[] {
  const text = answer.replace(CITE_RE, " ");
  const found = new Set<string>();
  for (const m of text.match(FIG_RE) ?? []) {
    const bare = m.replace(/^\$/, "");
    const plain = bare.replace(/,/g, "");
    if (/^(19|20)\d\d$/.test(plain)) continue; // skip years
    found.add(bare);
  }
  return [...found];
}

function markFigures(text: string, figs: string[], keyBase: string): React.ReactNode {
  if (!figs.length) return text;
  const re = new RegExp(`(?<![\\d,.])(${figs.map((f) => f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})(?![\\d,]|\\.\\d)`, "g");
  const out: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(re)) {
    out.push(text.slice(last, m.index));
    out.push(<mark className="hl" key={`${keyBase}-${m.index}`}>{m[0]}</mark>);
    last = (m.index ?? 0) + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}

/** Inline markdown: **bold** (drawn with the highlighter when it holds a figure) and footnote refs. */
function Inline({ text, order, onRef }: { text: string; order: Map<string, number>; onRef: (id: string) => void }) {
  const out: React.ReactNode[] = [];
  let last = 0;
  let k = 0;
  const pieces: { start: number; end: number; node: React.ReactNode }[] = [];
  for (const m of text.matchAll(CITE_RE)) {
    const ids = (m[1] ?? m[2]).match(ID_RE) ?? [];
    pieces.push({
      start: m.index ?? 0,
      end: (m.index ?? 0) + m[0].length,
      node: (
        <Fragment key={`c${k++}`}>
          {ids.map((id) => (
            <a key={id} className="ref" href={`#${anchor(id)}`} title={id} onClick={() => onRef(id)}>
              {order.get(id) ?? "?"}
            </a>
          ))}
        </Fragment>
      ),
    });
  }
  for (const m of text.matchAll(/\*\*([^*]+)\*\*/g)) {
    const inner = m[1];
    pieces.push({
      start: m.index ?? 0,
      end: (m.index ?? 0) + m[0].length,
      node: /\d/.test(inner) ? (
        <strong className="hl" key={`b${k++}`}>{inner}</strong>
      ) : (
        <strong key={`b${k++}`}>{inner}</strong>
      ),
    });
  }
  pieces.sort((a, b) => a.start - b.start);
  for (const p of pieces) {
    if (p.start < last) continue;
    out.push(text.slice(last, p.start), p.node);
    last = p.end;
  }
  out.push(text.slice(last));
  return <>{out}</>;
}

function Answer({ text, order, onRef }: { text: string; order: Map<string, number>; onRef: (id: string) => void }) {
  const blocks: React.ReactNode[] = [];
  let list: string[] = [];
  const flush = () => {
    if (list.length)
      blocks.push(
        <ul key={`l${blocks.length}`}>
          {list.map((l, i) => <li key={i}><Inline text={l} order={order} onRef={onRef} /></li>)}
        </ul>,
      );
    list = [];
  };
  for (const raw of text.split(/\n+/)) {
    const line = raw.trim();
    if (!line) continue;
    const item = line.match(/^(?:[-*•]|\d+\.)\s+(.*)$/);
    if (item) { list.push(item[1]); continue; }
    flush();
    blocks.push(<p key={`p${blocks.length}`}><Inline text={line} order={order} onRef={onRef} /></p>);
  }
  flush();
  return <div className="answer">{blocks}</div>;
}

/** A retrieved chunk: prose lines as paragraphs, pipe tables as real tables, quoted figures marked. */
function Excerpt({ chunk, figs }: { chunk: Chunk; figs: string[] }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = box.current;
    const hit = el?.querySelector<HTMLElement>("tr.hit, mark");
    if (el && hit && hit.offsetTop > el.clientHeight - 60) el.scrollTop = hit.offsetTop - 80;
  }, [chunk.chunk_id]);
  const blocks: ({ t: "p"; text: string } | { t: "table"; rows: string[][] })[] = [];
  let rows: string[][] | null = null;
  for (const raw of chunk.text.split("\n")) {
    const line = raw.trim();
    if (line.startsWith("|")) {
      const cells = line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
      if (cells.every((c) => /^:?-{2,}:?$/.test(c))) continue;
      (rows ??= []).push(cells);
    } else {
      if (rows) { blocks.push({ t: "table", rows }); rows = null; }
      if (line && !(blocks.length === 0 && line === chunk.section)) blocks.push({ t: "p", text: line });
    }
  }
  if (rows) blocks.push({ t: "table", rows });

  const isNum = (c: string) => /\d/.test(c) && /^[\s$€£(),.%\d-]+$/.test(c);
  const hasFig = (cells: string[]) => figs.some((f) => cells.some((c) => c.replace(/^\$/, "") === f));

  return (
    <div className="excerpt" ref={box}>
      {blocks.map((b, i) =>
        b.t === "p" ? (
          <p key={i}>{markFigures(b.text, figs, `${i}`)}</p>
        ) : (
          <table key={i}>
            <tbody>
              {b.rows.map((r, j) => {
                if (r.every((c) => !c)) return null;
                if (j === 0 && !r[0] && r.slice(1).some((c) => c && !isNum(c)))
                  return <tr key={j}>{r.map((c, n) => <th key={n} className={n ? "n" : undefined}>{c}</th>)}</tr>;
                return (
                  <tr key={j} className={hasFig(r) ? "hit" : undefined}>
                    {r.map((c, n) => (
                      <td key={n} className={isNum(c) ? "n" : undefined}>{markFigures(c, figs, `${i}-${j}-${n}`)}</td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        ),
      )}
    </div>
  );
}

function Note({ chunk, n, figs, flash, open }: { chunk: Chunk; n: number; figs: string[]; flash: boolean; open: boolean }) {
  return (
    <article id={anchor(chunk.chunk_id)} className={`note sheet${flash ? " flash" : ""}`}>
      <header>
        <span className="num">{n}</span>
        <h3>{docLabel(chunk)}, {pages(chunk.pages)}</h3>
        {chunk.section && <div className="where">{chunk.section.length > 80 ? chunk.section.slice(0, 78) + "…" : chunk.section}</div>}
        <div className="match" title="Cosine similarity between the question and this passage">
          <i><b style={{ width: `${Math.max(0, Math.min(1, (chunk.score - 0.5) / 0.4)) * 100}%` }} /></i>
          Match {chunk.score.toFixed(2)}
        </div>
      </header>
      {open && <Excerpt chunk={chunk} figs={figs} />}
    </article>
  );
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [slow, setSlow] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [flash, setFlash] = useState<string | null>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!loading) return;
    setStep(0);
    setSlow(false);
    const t = [setTimeout(() => setStep(1), 700), setTimeout(() => setStep(2), 1600), setTimeout(() => setSlow(true), 9000)];
    return () => t.forEach(clearTimeout);
  }, [loading]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${el.scrollHeight}px`;
  }, [question, loading, result, error]);

  async function ask(q: string) {
    if (!q.trim() || loading) return;
    setLoading(true);
    setError(null);
    setResult(null);
    // the server gives up at ~50 s; never leave the page spinning if the connection stalls
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 70_000);
    try {
      const r = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }),
        signal: ctl.signal,
      });
      const body = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `the server returned ${r.status}`);
      setResult(body as Result);
    } catch (e) {
      setError(ctl.signal.aborted ? "no response after 70 s" : e instanceof Error ? e.message : String(e));
    } finally {
      clearTimeout(timer);
      setLoading(false);
    }
  }

  function onRef(id: string) {
    setFlash(id);
    setTimeout(() => setFlash(null), 1400);
  }

  const order = new Map<string, number>();
  result?.chunks.forEach((c, i) => order.set(c.chunk_id, i + 1));
  const figs = result ? answerFigures(result.answer) : [];
  const refused = result && result.status !== "answered";
  const cited = result?.chunks.filter((c) => c.cited) ?? [];
  const others = result?.chunks.filter((c) => !c.cited) ?? [];
  const idle = !result && !loading && !error;

  return (
    <>
      <div className="masthead">
        <a className="wordmark" href="/" onClick={(e) => { e.preventDefault(); setResult(null); setError(null); setQuestion(""); }}>
          Footnote<sup>1</sup>
        </a>
        <nav>
          <a className="long" href={`${REPO}#answer-accuracy-phase-4`}>How it&apos;s graded</a>
          <a href={REPO}>Code on GitHub</a>
        </nav>
      </div>

      <main>
        {idle && (
          <section className="intro">
            <h1>Ask a question about a 10-K.</h1>
            <p>
              Footnote searches <strong>84 SEC filings</strong> from 3M to Verizon and answers only from what it finds,
              with a footnote on every claim. If the filings don&apos;t say, it tells you instead of guessing.
            </p>
          </section>
        )}

        <div className={`ask${idle ? "" : " compact"}`}>
          <form className="sheet" onSubmit={(e) => { e.preventDefault(); ask(question); }}>
            <textarea
              ref={box}
              rows={1}
              value={question}
              maxLength={600}
              aria-label="Your question"
              placeholder="Ask about revenue, cash flow, debt or segments for any company in the set"
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(question); }
              }}
            />
            <button type="submit" disabled={loading || !question.trim()}>{loading ? "Answering" : "Ask"}</button>
          </form>
          {idle && <p className="hint">Press <kbd>Enter</kbd> to ask, <kbd>Shift</kbd>+<kbd>Enter</kbd> for a new line.</p>}
        </div>

        {idle && (
          <>
            <section className="examples">
              <h2>Or try one of these</h2>
              <ul>
                {EXAMPLES.map((e) => (
                  <li key={e.q}>
                    <button type="button" onClick={() => { setQuestion(e.q); ask(e.q); }}>
                      <span>{e.company}</span>
                      {e.q}
                    </button>
                  </li>
                ))}
              </ul>
            </section>
            <p className="proof">
              Graded on all 150 FinanceBench questions, it gets 36% exactly right. Most of the rest are honest
              refusals, not made-up numbers. <a href={`${REPO}#answer-accuracy-phase-4`}>See the full eval</a>.
            </p>
          </>
        )}

        {loading && (
          <section className="working" aria-live="polite">
            <ol>
              {STEPS.map((s, i) => (
                <li key={s} className={i < step ? "done" : i === step ? "now" : undefined}>{s}</li>
              ))}
            </ol>
            {slow && <p className="slow">Still working. The first question after a quiet spell can take a few extra seconds while the server wakes up.</p>}
          </section>
        )}

        {error && (
          <section className="error" role="alert">
            <p>Couldn&apos;t get an answer: {error}. Try again in a minute; the free model tier may be busy.</p>
          </section>
        )}

        {result && (
          <div className="reading">
            <section className="answer-col">
              <h1 className="asked">{result.question}</h1>
              {refused ? (
                <div className="refused">
                  <h3>The filings Footnote found don&apos;t answer this.</h3>
                  <p>{result.answer.replace(/^INSUFFICIENT_CONTEXT:\s*/i, "")}</p>
                  {result.companies?.length > 0 && (
                    <p className="covered">
                      Footnote didn&apos;t recognize a company it covers in your question. It has filings for:{" "}
                      {result.companies.join(", ")}.
                    </p>
                  )}
                </div>
              ) : (
                <Answer text={result.answer} order={order} onRef={onRef} />
              )}
              {result.fallback_reason && (
                <p className="notice">
                  Answered by the smaller backup model ({result.model.replace(/^openai\//, "")}) because the main one was rate-limited.
                </p>
              )}
              <div className="byline">
                <p>
                  Found the evidence in {(result.latency_ms.retrieval / 1000).toFixed(1)} s and wrote the answer in{" "}
                  {(result.latency_ms.generation / 1000).toFixed(1)} s with {result.model.replace(/^openai\//, "")}.
                  {result.attempts > 1 && " The first draft cited a passage it wasn't given, so it was rewritten once."}
                </p>
              </div>
            </section>

            <aside className="margin" aria-label="Evidence">
              {cited.length > 0 && (
                <>
                  <h2>{cited.length === 1 ? "The passage it cites" : `The ${cited.length} passages it cites`}</h2>
                  {cited.map((c) => (
                    <Note key={c.chunk_id} chunk={c} n={order.get(c.chunk_id)!} figs={figs} flash={flash === c.chunk_id} open />
                  ))}
                </>
              )}
              {others.length > 0 && (
                <details className="others" open={cited.length === 0}>
                  <summary>
                    {cited.length === 0
                      ? `The ${others.length} passages it read`
                      : `${others.length} more passages it read but didn't cite`}
                  </summary>
                  {others.map((c) => (
                    <Note key={c.chunk_id} chunk={c} n={order.get(c.chunk_id)!} figs={figs} flash={flash === c.chunk_id} open />
                  ))}
                </details>
              )}
            </aside>
          </div>
        )}
      </main>

      <footer>
        <p>
          Search: bge-small embeddings over 256-token passages in pgvector, top 5. Answers: gpt-oss-120b on Groq, limited
          to the retrieved passages, with every citation checked; gpt-oss-20b steps in if 120b is rate-limited.
        </p>
        <p>
          Questions and filings from <a href="https://github.com/patronus-ai/financebench">FinanceBench</a> (CC BY-NC 4.0).
          Non-commercial use only. Built by Vishrut Talla.
        </p>
      </footer>
    </>
  );
}
