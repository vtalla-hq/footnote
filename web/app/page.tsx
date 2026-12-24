"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { EXAMPLE, REFUSAL, RESULTS_FILE, TALLY } from "./example";
import { Annotated, CitedPassage, PassageList, type NoteInfo } from "./reading";
import { answerFigures, citedIds, docLabel, pages, type Result } from "./text";

const REPO = "https://github.com/vtalla-hq/footnote";

const EXAMPLES = [
  { label: "Best Buy inventory", q: "What is Best Buy's FY2023 inventory amount in USD millions?" },
  { label: "3M capital spending", q: "What is the FY2018 capital expenditure amount (in USD millions) for 3M?" },
  { label: "PepsiCo geographies", q: "What are the geographies that Pepsico primarily operates in as of FY2022?" },
  { label: "AMD liquidity", q: "Does AMD have a reasonably healthy liquidity profile based on its quick ratio for FY22?" },
];

const STEPS = ["Searching 84 filings", "Reading the closest passages", "Writing an answer with footnotes"];

const TOTAL = TALLY.reduce((sum, t) => sum + t.n, 0);

const EXAMPLE_NOTES: NoteInfo[] = citedIds(EXAMPLE.answer).map((id, i) => ({
  id,
  n: i + 1,
  title: EXAMPLE.notes[id].title,
  body: () => <p className="where">{EXAMPLE.notes[id].page}</p>,
}));

const shortModel = (m: string) => m.replace(/^openai\//, "");

function Landing() {
  return (
    <>
      <section className="wrap example" aria-label="Example answer">
        <Annotated
          answer={EXAMPLE.answer}
          notes={EXAMPLE_NOTES}
          showLink
          head={
            <>
              <p className="tag"><b>Example</b><span>A saved answer from the eval, graded correct</span></p>
              <h2 className="asked">{EXAMPLE.question}</h2>
            </>
          }
          foot={
            <p className="small">
              The eval saved which pages were cited, not their text. When you ask, the passage itself is in the note.
            </p>
          }
        />
      </section>

      <section className="wrap two">
        <div>
          <p className="tag"><b>Example</b><span>A saved refusal from the same eval</span></p>
          <h2 className="asked">{REFUSAL.question}</h2>
          <p className="no">{REFUSAL.answer}</p>
        </div>
        <p className="beside end">FinanceBench does have an answer to this one. Footnote missed it, and said so instead of making one up.</p>
      </section>

      <section className="wrap score">
        <div>
          <h2>How often it&apos;s right</h2>
          <div className="tally" aria-hidden="true">
            {TALLY.map((t) => <i key={t.key} className={t.key} style={{ flexGrow: t.n }} />)}
          </div>
          <table>
            <thead><tr><th>Outcome</th><th>Questions</th><th>Share</th></tr></thead>
            <tbody>
              {TALLY.map((t) => (
                <tr key={t.key}>
                  <th scope="row"><i className={t.key} aria-hidden="true" />{t.label}</th>
                  <td>{t.n}</td>
                  <td>{Math.round((t.n / TOTAL) * 100)}%</td>
                </tr>
              ))}
            </tbody>
            <tfoot><tr><th scope="row">All FinanceBench questions</th><td>{TOTAL}</td><td>100%</td></tr></tfoot>
          </table>
        </div>
        <p className="beside end">
          Eval run of November 25, 2026, graded by a second model. The live demo has searched differently since then and hasn&apos;t been re-graded.{" "}
          <a href={`${REPO}/blob/main/${RESULTS_FILE}`}>See every question and answer</a>.
        </p>
      </section>
    </>
  );
}

function Answered({ result }: { result: Result }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus({ preventScroll: true }); }, [result]);

  const { figs, notes, others } = useMemo(() => {
    const figs = answerFigures(result.answer);
    const byId = new Map(result.chunks.map((c) => [c.chunk_id, c]));
    const notes: NoteInfo[] = citedIds(result.answer).flatMap((id) => {
      const c = byId.get(id);
      return c ? [{ id, title: `${docLabel(c)}, ${pages(c.pages)}`, chunk: c }] : [];
    }).map(({ chunk, ...rest }, i, all) => ({
      ...rest,
      n: i + 1,
      body: (picked) => <CitedPassage chunk={chunk} figs={figs} brief={all.length > 3 && !picked} />,
    }));
    return { figs, notes, others: result.chunks.filter((c) => !notes.some((n) => n.id === c.chunk_id)) };
  }, [result]);

  const asked = <h1 className="asked" ref={heading} tabIndex={-1}>{result.question}</h1>;
  const colophon = (
    <>
      {result.fallback_reason && (
        <p className="notice">
          Answered by the smaller backup model ({shortModel(result.model)}) because the main one was rate-limited.
        </p>
      )}
      <p className="small">
        Found the evidence in {(result.latency_ms.retrieval / 1000).toFixed(1)} s and wrote the answer in{" "}
        {(result.latency_ms.generation / 1000).toFixed(1)} s with {shortModel(result.model)}.
        {result.attempts > 1 && " The first draft cited a passage it wasn't given, so it was rewritten once."}
      </p>
    </>
  );

  if (result.status !== "answered")
    return (
      <section className="wrap two result">
        <div>
          {asked}
          <p className="no">The filings Footnote found don&apos;t answer this.</p>
          <p className="why">{result.answer.replace(/^INSUFFICIENT_CONTEXT:\s*/i, "")}</p>
          {result.companies?.length > 0 && (
            <div className="covered">
              <p>Footnote didn&apos;t recognize a company it covers in your question. It has filings for:</p>
              <ul>{result.companies.map((c) => <li key={c}>{c}</li>)}</ul>
            </div>
          )}
          {colophon}
        </div>
        {others.length > 0 && (
          <aside className="beside read">
            <h2>{others.length === 1 ? "The passage it read" : `The ${others.length} passages it read`}</h2>
            <PassageList chunks={others} first={1} figs={[]} />
          </aside>
        )}
      </section>
    );

  return (
    <section className="wrap result">
      <Annotated
        answer={result.answer}
        notes={notes}
        head={asked}
        foot={
          <>
            {colophon}
            {others.length > 0 && (
              <details className="read others">
                <summary>{others.length === 1 ? "1 more passage it read but didn't cite" : `${others.length} more passages it read but didn't cite`}</summary>
                <PassageList chunks={others} first={notes.length + 1} figs={figs} />
              </details>
            )}
          </>
        }
      />
    </section>
  );
}

export default function Home() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [slow, setSlow] = useState(false);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [asked, setAsked] = useState("");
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
    if (loading) return;
    if (!q.trim()) { box.current?.focus(); return; }
    setAsked(q.trim());
    window.scrollTo({ top: 0 });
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
      if ((body as Result).status === "answered") setQuestion(""); // a refused question stays, ready to reword
    } catch (e) {
      setError(ctl.signal.aborted ? "no response after 70 s" : e instanceof Error ? e.message : String(e));
    } finally {
      clearTimeout(timer);
      setLoading(false);
    }
  }

  const idle = !result && !loading && !error;

  return (
    <>
      <div className={`band${idle ? "" : " compact"}`}>
        <div className="wrap">
          <header className="masthead">
            <a className="wordmark" href="/" onClick={(e) => { e.preventDefault(); if (loading) return; setResult(null); setError(null); setQuestion(""); }}>
              Footnote<sup>1</sup>
            </a>
            <nav>
              <a href={`${REPO}#answer-accuracy-phase-4`}>How it&apos;s graded</a>
              <a href={REPO}>Code<span className="long"> on GitHub</span></a>
            </nav>
          </header>

          <div className="hero">
            <div className="lead">
              {idle && (
                <>
                  <h1>Ask a question about a 10-K.</h1>
                  <p>
                    Footnote searches <strong>84 SEC filings</strong> from 3M to Verizon and answers only from what it finds,
                    with a footnote on every claim. If the filings don&apos;t say, it tells you instead of
                    guessing.<a className="ref" href="#graded" aria-label="Note: how often it is right">*</a>
                  </p>
                </>
              )}
              <form className="ask" onSubmit={(e) => { e.preventDefault(); ask(question); }}>
                <textarea
                  ref={box}
                  rows={1}
                  value={question}
                  maxLength={600}
                  aria-label="Your question"
                  placeholder={result ? "Ask another question" : "Revenue, cash flow, debt…"}
                  onChange={(e) => setQuestion(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); ask(question); }
                  }}
                />
                <button type="submit" disabled={loading}>{loading ? "Answering" : "Ask"}</button>
              </form>
              {idle && (
                <ul className="try" aria-label="Questions to try">
                  {EXAMPLES.map((e) => (
                    <li key={e.q}>
                      <button type="button" title={e.q} aria-label={`${e.label}: ${e.q}`} onClick={() => { setQuestion(e.q); ask(e.q); }}>{e.label}</button>
                    </li>
                  ))}
                </ul>
              )}
              {idle && <p className="hint">Press Enter to ask, Shift+Enter for a new line.</p>}
            </div>
            {idle && (
              <p className="graded" id="graded">
                <span className="num" aria-hidden="true">*</span>
                <span>
                  Graded on all 150 FinanceBench questions, it gets <strong>36% exactly right</strong>. Most of the rest are honest
                  refusals, not made-up numbers. <a href={`${REPO}#answer-accuracy-phase-4`}>See the full eval</a>.
                </span>
              </p>
            )}
          </div>
        </div>
      </div>

      <main>
        {idle && <Landing />}

        {loading && (
          <section className="wrap working">
            <h1 className="asked">{asked}</h1>
            <div className="steps" role="status">
              <ol>
                {STEPS.map((s, i) => (
                  <li key={s} className={i < step ? "done" : i === step ? "now" : undefined} aria-current={i === step ? "step" : undefined}>
                    <span className="num">{i + 1}</span>{s}
                  </li>
                ))}
              </ol>
              {slow && <p className="small">Still working. The first question after a quiet spell can take a few extra seconds while the server wakes up.</p>}
            </div>
            <div className="blank" aria-hidden="true"><i /><i /><i /><i /><i /></div>
          </section>
        )}

        {error && (
          <section className="wrap two result">
            <div role="alert">
              <h1 className="asked">{asked}</h1>
              <p className="no">Couldn&apos;t get an answer.</p>
              <p className="why">{error[0].toUpperCase() + error.slice(1)}. Try again in a minute; the free model tier may be busy.</p>
              <button type="button" className="again" onClick={() => ask(asked)}>Try again</button>
            </div>
          </section>
        )}

        {result && <Answered result={result} />}
      </main>

      <footer className="wrap">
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
