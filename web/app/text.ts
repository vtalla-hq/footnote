export type Chunk = {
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

export type Result = {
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

const CITE_RE = /\[([^\[\]]*::p\d{4}::\d{2}[^\[\]]*)\]|【([^【】]*::p\d{4}::\d{2}[^【】]*)】/g;
const ID_RE = /[A-Za-z0-9_.&-]+::p\d{4}::\d{2}/g;
const FIG_RE = /\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+\.\d+|\$?\d{3,}/g;

export const anchor = (id: string) => `n-${id.replace(/[^A-Za-z0-9]+/g, "-")}`;
export const pages = (p: number[]) => (p.length === 1 ? `page ${p[0]}` : `pages ${p[0]}–${p[p.length - 1]}`);
export const docLabel = (c: { company: string; doc_type: string; fiscal_year: number | null }) =>
  `${c.company} ${c.doc_type}${c.fiscal_year ? `, FY${c.fiscal_year}` : ""}`;

/** The model writes U+2011 hyphens and thin spaces that the self-hosted fonts have no glyphs for. */
const plainGlyphs = (s: string) => s.replace(/\u2011/g, "-").replace(/\u202f/g, "\u00a0");

/** Cited chunk ids in order of first appearance: this is what the footnotes are numbered by. */
export function citedIds(answer: string): string[] {
  const ids = [...plainGlyphs(answer).matchAll(CITE_RE)].flatMap((m) => (m[1] ?? m[2]).match(ID_RE) ?? []);
  return [...new Set(ids)];
}

/** Figures quoted in the answer (e.g. "5,140"), so the same figures can be marked in the evidence. */
export function answerFigures(answer: string): string[] {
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

/** A run of text; when it is a claim, `key` identifies it and `ids` are the chunks cited right after it. */
export type Seg = { text: string; key?: string; ids?: string[] };

/** Split a line into claims and the citations that follow them. */
function segments(line: string, prefix: string): Seg[] {
  const groups: { start: number; end: number; ids: string[] }[] = [];
  for (const m of line.matchAll(CITE_RE)) {
    const ids = (m[1] ?? m[2]).match(ID_RE) ?? [];
    const start = m.index ?? 0;
    const prev = groups[groups.length - 1];
    if (prev && !line.slice(prev.end, start).trim()) {
      prev.end = start + m[0].length;
      prev.ids.push(...ids.filter((id) => !prev.ids.includes(id)));
    } else groups.push({ start, end: start + m[0].length, ids: [...new Set(ids)] });
  }
  const out: Seg[] = [];
  let last = 0;
  for (const g of groups) {
    const before = line.slice(last, g.start);
    // the claim is the sentence the citation closes, not everything since the previous one
    let cut = before.match(/^[\s.,;:]*/)![0].length;
    for (const b of before.matchAll(/(?<![A-Z])[.!?]\s+(?=[A-Z“"(])/g)) cut = (b.index ?? 0) + b[0].length;
    if (cut) out.push({ text: before.slice(0, cut) });
    out.push({ text: before.slice(cut).trimEnd(), key: `${prefix}.${out.length}`, ids: g.ids });
    last = g.end;
  }
  if (last < line.length) out.push({ text: line.slice(last) });
  // bold that runs across a split is closed at the split and reopened after it
  let open = false;
  for (const s of out) {
    if (open) s.text = `**${s.text}`;
    open = (s.text.match(/\*\*/g)?.length ?? 0) % 2 === 1;
    if (open) s.text += "**";
    s.text = s.text.replace(/\*\*(\s*)\*\*/g, "$1");
  }
  return out;
}

export type Block =
  | { t: "p"; segs: Seg[] }
  | { t: "h"; segs: Seg[] }
  | { t: "ul"; start: number; items: Seg[][] }
  | { t: "ol"; start: number; items: Seg[][] }
  | { t: "table"; rows: Seg[][][] };

const splitRow = (line: string) => line.replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
const isDivider = (cells: string[]) => cells.every((c) => /^:?-+:?$/.test(c));

export function parseAnswer(answer: string): Block[] {
  const blocks: Block[] = [];
  // a line holding only citations belongs to the line above it
  const text = plainGlyphs(answer).replace(/\n\s*(?=(?:(?:\[[^\[\]\n]*::p\d{4}::\d{2}[^\[\]\n]*\]|【[^【】\n]*::p\d{4}::\d{2}[^【】\n]*】)[ .]*)+(?:\n|$))/g, " ");
  text.split(/\n+/).forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return;
    const prev = blocks[blocks.length - 1];
    const item = line.match(/^(?:[-*•]|(\d+)[.)])\s+(.*)$/);
    if (item) {
      const t = item[1] ? "ol" : "ul";
      const segs = segments(item[2], `${i}`);
      if (prev?.t === t) prev.items.push(segs);
      else blocks.push({ t, start: Number(item[1] ?? 1), items: [segs] });
    } else if (line.startsWith("|") && line.endsWith("|")) {
      const cells = splitRow(line);
      if (isDivider(cells)) return;
      const row = cells.map((c, n) => segments(c, `${i}-${n}`));
      if (prev?.t === "table") prev.rows.push(row);
      else blocks.push({ t: "table", rows: [row] });
    } else {
      const head = line.match(/^#{1,6}\s+(.*)$/);
      blocks.push({ t: head ? "h" : "p", segs: segments(head ? head[1] : line, `${i}`) });
    }
  });
  return blocks;
}

export type PassageBlock = { t: "p"; text: string } | { t: "table"; rows: string[][] };

/** A retrieved chunk: prose lines and pipe tables. */
export function parsePassage(chunk: Chunk): PassageBlock[] {
  const blocks: PassageBlock[] = [];
  let rows: string[][] | null = null;
  for (const raw of chunk.text.split("\n")) {
    const line = raw.trim();
    if (line.startsWith("|")) {
      const cells = splitRow(line);
      if (isDivider(cells)) continue;
      (rows ??= []).push(cells);
    } else {
      if (rows) { blocks.push({ t: "table", rows }); rows = null; }
      if (line && !(blocks.length === 0 && line === chunk.section)) blocks.push({ t: "p", text: line });
    }
  }
  if (rows) blocks.push({ t: "table", rows });
  return blocks;
}

export const isNum = (c: string) => /\d/.test(c) && /^[\s$€£(),.%\d-]+$/.test(c);
export const isHeaderRow = (r: string[]) => !r[0] && r.slice(1).some((c) => c && !isNum(c));

export const figureRe = (figs: string[]) =>
  figs.length
    ? new RegExp(`(?<![\\d,.])(\\$?(?:${figs.map((f) => f.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")}))(?![\\d,]|\\.\\d)`, "g")
    : null;

/** The part of a passage worth showing in the margin: where the answer's figures are, or else its opening. */
export function keyLines(blocks: PassageBlock[], figs: string[]): PassageBlock[] {
  const re = figureRe(figs);
  const has = (s: string) => !!re && s.search(re) >= 0;
  const out: PassageBlock[] = [];
  for (const b of blocks) {
    if (out.length === 2) break;
    if (b.t === "table") {
      const hits = b.rows.filter((r) => r.some(has)).slice(0, 3);
      if (hits.length) out.push({ t: "table", rows: isHeaderRow(b.rows[0]) && !hits.includes(b.rows[0]) ? [b.rows[0], ...hits] : hits });
    } else if (has(b.text)) {
      const at = b.text.search(re!);
      const from = at > 130 ? b.text.indexOf(" ", at - 110) + 1 : 0;
      const to = b.text.length > at + 150 ? b.text.lastIndexOf(" ", at + 130) : b.text.length;
      out.push({ t: "p", text: `${from ? "… " : ""}${b.text.slice(from, Math.max(to, at + 1))}${to < b.text.length ? " …" : ""}` });
    }
  }
  if (out.length || !blocks.length) return out;
  const first = blocks[0];
  if (first.t === "table") return [{ t: "table", rows: first.rows.slice(0, 4) }];
  return [{ t: "p", text: first.text.length > 210 ? `${first.text.slice(0, first.text.lastIndexOf(" ", 200))} …` : first.text }];
}
