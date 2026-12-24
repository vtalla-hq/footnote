"use client";

import { Fragment, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import {
  anchor, docLabel, figureRe, isHeaderRow, isNum, keyLines, pages, parseAnswer, parsePassage,
  type Block, type Chunk, type PassageBlock, type Seg,
} from "./text";

const WIDE = "(min-width: 1000px)"; // keep in step with globals.css
const useWide = () =>
  useSyncExternalStore(
    (cb) => {
      const q = matchMedia(WIDE);
      q.addEventListener("change", cb);
      return () => q.removeEventListener("change", cb);
    },
    () => matchMedia(WIDE).matches,
    () => false,
  );
const useIsoLayoutEffect = typeof window === "undefined" ? useEffect : useLayoutEffect;
const calm = (): ScrollBehavior => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");

/* Passages */

function Marked({ text, figs }: { text: string; figs: string[] }) {
  const re = figureRe(figs);
  if (!re) return text;
  return text.split(re).map((s, i) => (i % 2 ? <mark className="hl" key={i}>{s}</mark> : s));
}

function PassageBlocks({ blocks, figs }: { blocks: PassageBlock[]; figs: string[] }) {
  const hit = (cells: string[]) => cells.some((c) => figs.includes(c.replace(/^\$/, "")));
  return (
    <div className="excerpt">
      {blocks.map((b, i) =>
        b.t === "p" ? (
          <p key={i}><Marked text={b.text} figs={figs} /></p>
        ) : (
          <div className="scroller" key={i}>
            <table>
              <tbody>
                {b.rows.map((r, j) => {
                  if (r.every((c) => !c)) return null;
                  if (j === 0 && isHeaderRow(r))
                    return <tr key={j}>{r.map((c, n) => <th key={n} className={n ? "n" : undefined}>{c}</th>)}</tr>;
                  return (
                    <tr key={j} className={hit(r) ? "hit" : undefined}>
                      {r.map((c, n) => <td key={n} className={isNum(c) ? "n" : undefined}><Marked text={c} figs={figs} /></td>)}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ),
      )}
    </div>
  );
}

const Where = ({ chunk }: { chunk: Chunk }) => (
  <p className="where">
    {chunk.section && <>{chunk.section.length > 80 ? chunk.section.slice(0, 78) + "…" : chunk.section}<br /></>}
    <span title="Cosine similarity between the question and this passage">Match {chunk.score.toFixed(2)}</span>
  </p>
);

/**
 * What a cited note holds: the lines the answer leans on, with the whole passage one press away.
 * `brief` notes (answers with many citations) keep to a line or two until the note is picked.
 */
export function CitedPassage({ chunk, figs, brief }: { chunk: Chunk; figs: string[]; brief?: boolean }) {
  const [full, setFull] = useState(false);
  const blocks = useMemo(() => parsePassage(chunk), [chunk]);
  const key = useMemo(() => keyLines(blocks, figs), [blocks, figs]);
  const shown = useMemo(() => {
    if (full) return blocks;
    const [first] = key;
    if (!brief || !first) return key;
    return [first.t === "table" ? { ...first, rows: first.rows.slice(+isHeaderRow(first.rows[0])).slice(0, 1) } : first];
  }, [blocks, key, full, brief]);
  const more = full || JSON.stringify(shown) !== JSON.stringify(blocks);
  return (
    <>
      <Where chunk={chunk} />
      <div className={brief && !full ? "brief" : undefined}><PassageBlocks blocks={shown} figs={figs} /></div>
      {more && (
        <button type="button" className="more" aria-expanded={full} onClick={() => setFull(!full)}>
          {full ? "Show less" : "Read the whole passage"}
        </button>
      )}
    </>
  );
}

/** Passages that were read but not cited: one ruled line each, opening to the text. */
export function PassageList({ chunks, first, figs }: { chunks: Chunk[]; first: number; figs: string[] }) {
  return (
    <ol className="passages">
      {chunks.map((c, i) => (
        <li key={c.chunk_id} id={anchor(c.chunk_id)}>
          <details>
            <summary>
              <span className="num">{first + i}</span>
              <span className="t">{docLabel(c)}, {pages(c.pages)}</span>
              <span className="s" title="Cosine similarity between the question and this passage">Match {c.score.toFixed(2)}</span>
            </summary>
            {c.section && <p className="where">{c.section}</p>}
            <PassageBlocks blocks={parsePassage(c)} figs={figs} />
          </details>
        </li>
      ))}
    </ol>
  );
}

/* The annotated answer */

export type NoteInfo = { id: string; n: number; title: string; body: (picked: boolean) => React.ReactNode };
type Link = { id: string; key?: string }; // a note, and the claim it was reached from

function Bold({ text }: { text: string }) {
  return text.split(/\*\*([^*]+)\*\*/).map((s, i) =>
    i % 2 ? <strong key={i} className={/\d/.test(s) ? "hl" : undefined}>{s}</strong> : <Fragment key={i}>{s}</Fragment>,
  );
}

export function Annotated({ answer, notes, head, foot, showLink }: {
  answer: string;
  notes: NoteInfo[];
  head: React.ReactNode;
  foot?: React.ReactNode;
  showLink?: boolean; // at rest, draw the first claim's link so it's clear how the page works
}) {
  const wide = useWide();
  const wrap = useRef<HTMLDivElement>(null);
  const aside = useRef<HTMLElement>(null);
  const [hover, setHover] = useState<Link | null>(null);
  const [pin, setPin] = useState<Link | null>(null);
  const [leader, setLeader] = useState<string | null>(null);
  const blocks = useMemo(() => parseAnswer(answer), [answer]);
  const rest = useMemo<Link | null>(() => (showLink && notes[0] ? { id: notes[0].id } : null), [showLink, notes]);
  const active = wide ? hover ?? pin ?? rest : pin;
  const byId = useMemo(() => new Map(notes.map((n) => [n.id, n])), [notes]);

  const marker = useCallback(
    (l: Link) =>
      [...(wrap.current?.querySelectorAll<HTMLElement>("a.ref") ?? [])].find(
        (a) => a.dataset.id === l.id && (!l.key || a.dataset.key === l.key),
      ),
    [],
  );

  // Set each note level with its first marker, pushed down only when the one above is in the way.
  const place = useCallback(() => {
    const box = aside.current;
    if (!box) return;
    const els = [...box.querySelectorAll<HTMLElement>(".note")];
    if (!wide) {
      box.classList.remove("placed");
      box.style.minHeight = "";
      return;
    }
    box.classList.add("placed");
    const top = box.getBoundingClientRect().top;
    let y = 0;
    for (const el of els) {
      const m = marker({ id: el.dataset.id! });
      if (m) y = Math.max(y, m.getBoundingClientRect().top - top - 10);
      el.style.top = `${y}px`;
      y += el.offsetHeight + 14;
    }
    box.style.minHeight = `${y}px`;
  }, [wide, marker]);

  // A pen line from the marker, under its line of text, across the gutter to the note.
  const draw = useCallback(() => {
    const m = active && marker(active);
    const note = active && aside.current?.querySelector<HTMLElement>(`[id="${anchor(active.id)}"]`);
    if (!wide || !m || !note || !wrap.current || !aside.current) return setLeader(null);
    const o = wrap.current.getBoundingClientRect();
    const a = m.getBoundingClientRect();
    const b = note.getBoundingClientRect();
    const r = (v: number) => Math.round(v) + 0.5;
    const y = r(a.bottom - o.top + 9);
    setLeader(`M${r(a.left - o.left)} ${y}H${r(aside.current.getBoundingClientRect().left - o.left - 18)}V${r(b.top - o.top + 19)}H${r(b.left - o.left)}`);
  }, [active, wide, marker]);

  useIsoLayoutEffect(() => {
    const go = () => { place(); draw(); };
    go();
    const ro = new ResizeObserver(go);
    wrap.current?.querySelectorAll(".answer, .note").forEach((el) => ro.observe(el));
    document.fonts?.ready.then(go);
    return () => ro.disconnect();
  }, [place, draw, notes]);

  useEffect(() => { setPin(null); setHover(null); }, [answer]);
  useEffect(() => {
    if (!pin && !hover) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { setPin(null); setHover(null); } };
    document.addEventListener("keydown", key);
    return () => document.removeEventListener("keydown", key);
  }, [pin, hover]);

  function press(l: Link) {
    const same = pin?.id === l.id && pin.key === l.key;
    setPin(same ? null : l);
    if (same) return;
    requestAnimationFrame(() => {
      const el = wide ? document.getElementById(anchor(l.id)) : wrap.current?.querySelector(".inline-note");
      el?.scrollIntoView({ block: "nearest", behavior: calm() });
    });
  }
  function back(id: string) {
    const m = marker({ id });
    if (!m) return;
    if (wide) setPin({ id, key: m.dataset.key });
    m.focus({ preventScroll: true });
    m.scrollIntoView({ block: "center", behavior: calm() });
  }
  const over = (l: Link | null) => (e: React.PointerEvent) => { if (e.pointerType === "mouse") setHover(l); };

  const lit = (s: Seg) => !!active && !!s.ids?.includes(active.id) && (!active.key || active.key === s.key);

  const line = (segs: Seg[]) =>
    segs.map((s, i) =>
      !s.ids ? <Bold key={i} text={s.text} /> : (
        <Fragment key={i}>
          <span className={`claim${lit(s) ? " lit" : ""}`} onPointerEnter={over({ id: s.ids[0], key: s.key })} onPointerLeave={over(null)}>
            <Bold text={s.text} />
          </span>
          {s.ids.map((id) => {
            const l = { id, key: s.key };
            const note = byId.get(id);
            const open = pin?.id === id && pin.key === s.key;
            return (
              <a
                key={id}
                className={`ref${active?.id === id && lit(s) ? " lit" : ""}`}
                href={`#${anchor(id)}`}
                data-id={id}
                data-key={s.key}
                aria-label={`Footnote ${note?.n ?? "?"}${note ? `: ${note.title}` : ""}`}
                aria-expanded={wide ? undefined : open}
                onPointerEnter={over(l)}
                onPointerLeave={over(null)}
                onFocus={(e) => e.currentTarget.matches(":focus-visible") && setHover(l)}
                onBlur={() => setHover(null)}
                onClick={(e) => { e.preventDefault(); press(l); }}
              >
                {note?.n ?? "?"}
              </a>
            );
          })}
        </Fragment>
      ),
    );

  // On a phone there is no margin, so a tapped note opens right under the claim.
  const inline = (segs: Seg[]) => {
    const note = !wide && pin && segs.some((s) => s.key === pin.key) && byId.get(pin.id);
    return note ? (
      <div className="inline-note" role="group" aria-label={`Footnote ${note.n}`}>
        <NoteHead note={note}><button type="button" className="close" onClick={() => setPin(null)}>Close</button></NoteHead>
        {note.body(true)}
      </div>
    ) : null;
  };

  const block = (b: Block, i: number) => {
    if (b.t === "table") {
      const [th, ...rows] = b.rows;
      return (
        <Fragment key={i}>
          <div className="scroller"><table>
            <thead><tr>{th.map((c, n) => <th key={n}>{line(c)}</th>)}</tr></thead>
            <tbody>{rows.map((r, j) => <tr key={j}>{r.map((c, n) => <td key={n}>{line(c)}</td>)}</tr>)}</tbody>
          </table></div>
          {inline(b.rows.flat(2))}
        </Fragment>
      );
    }
    if (b.t === "ul" || b.t === "ol") {
      const List = b.t;
      return <List key={i} {...(b.t === "ol" ? { start: b.start } : {})}>{b.items.map((s, j) => <li key={j}>{line(s)}{inline(s)}</li>)}</List>;
    }
    const Tag = b.t === "h" ? "h3" : "p";
    return <Fragment key={i}><Tag>{line(b.segs)}</Tag>{inline(b.segs)}</Fragment>;
  };

  return (
    <div className="reading" ref={wrap}>
      <div className="answer-col">
        {head}
        <div className="answer">{blocks.map(block)}</div>
        {foot}
      </div>
      <aside className="margin" aria-label="Footnotes" ref={aside}>
        {notes.map((n) => (
          <article
            key={n.id}
            id={anchor(n.id)}
            data-id={n.id}
            className={`note${active?.id === n.id ? " lit" : ""}`}
            onPointerEnter={over({ id: n.id })}
            onPointerLeave={over(null)}
          >
            <NoteHead note={n} onBack={() => back(n.id)} />
            {n.body(pin?.id === n.id)}
          </article>
        ))}
      </aside>
      {leader && <svg className="leader" aria-hidden="true"><path key={leader} d={leader} pathLength={1} /></svg>}
    </div>
  );
}

function NoteHead({ note, onBack, children }: { note: NoteInfo; onBack?: () => void; children?: React.ReactNode }) {
  return (
    <span className="note-head">
      {onBack ? (
        <button type="button" className="num" onClick={onBack} aria-label={`Back to the claim for footnote ${note.n}`}>{note.n}</button>
      ) : (
        <span className="num">{note.n}</span>
      )}
      <strong>{note.title}</strong>
      {children}
    </span>
  );
}
