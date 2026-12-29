/**
 * ColabFold's complex A3M, read as ColabFold writes it (colabfold 1.6.3 input.py:51-86) - the twin of af3_export.h's
 * `colabFoldChains`, `splitColabFoldA3m` and `spreadOverCopies` (colabfold-cpp 9b0064e, 5eb2e39) and of af2_export.h's
 * refusal of one given as a single chain (84a2fcb).
 *
 * The file is a `#<lengths>\t<copies>` line, the PAIRED block (its first record `>101\t102`, each row the chains side
 * by side, a row's index its pairing), then from `>101` each chain's OWN rows, padded with gaps over the others. It
 * holds each DISTINCT chain once, so a job such as A:A:B:B reads it with every copy taking its own chain's rows.
 *
 * 🔴 READ AS ONE UNPAIRED TEXT, ITS PAIRED ROWS LOST THEIR PAIRING: the page recorded an uploaded or pasted A3M as
 * the unpaired block, so a heteromer's paired rows were shifted against their partners and the gap padding counted in
 * the profile. And its `#` line is skipped by `parseA3m`, so the same file over ONE row folded a heterodimer as one
 * fused chain.
 */
import { unixLineEnds } from "../../input/a3m.js";
import { splitMerged } from "./family-msa.js";

/** the first record's aligned sequence (af3_export.h a3mQuery) */
function a3mQuery(text) {
  const first = text.indexOf("\n>");
  const start = text.startsWith(">") ? 0 : first < 0 ? -1 : first + 1;
  if (start < 0) return "";
  const second = text.indexOf("\n>", start + 1);
  const slice = second < 0 ? text.slice(start) : text.slice(start, second);
  let query = "";
  for (const raw of slice.split(/\r?\n/).slice(1)) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) continue;
    for (const ch of line) if ((ch >= "A" && ch <= "Z") || ch === "-") query += ch;
  }
  return query;
}

/** the chains such a file holds: each distinct one once, if that is its width - else all, for the query check to judge */
export function colabFoldChains(text, proteins) {
  const distinct = [...new Set(proteins)];
  const columns = distinct.reduce((sum, chain) => sum + chain.length, 0);
  return text[0] === "#" && a3mQuery(text).length === columns ? distinct : proteins;
}

/**
 * The paired block and one alignment a held chain, or null (and nothing read) for any other file. The chains are the
 * ones its query covers - not the header's lengths, which a trimmed file may keep. A file with no `>101` block is the
 * paired block alone, each chain's own alignment its query (ColabFold's unserialize_msa reads it so): read as one
 * unpaired text, each chain's rows were deduplicated apart and the pairing shifted (af3_export.h twin)
 */
export function splitColabFoldA3m(original, held) {
  const own = original.indexOf("\n>101\n");
  const text = own >= 0 || original === "" || original.endsWith("\n") ? original : `${original}\n`;
  const header = text.search(/[^#0-9,\t]/);
  if (text === "" || text[0] !== "#" || text.indexOf("\n>101\t102") !== header) return null;
  const at = own >= 0 ? own : text.length - 1;
  const query = a3mQuery(text);
  const lengths = [], ids = [];
  for (let c = 0, columns = 0; c < held.length && columns < query.length; c += 1) {
    lengths.push(held[c].length); ids.push(c + 1);
    columns += held[c].length;
  }
  return { paired: [text.slice(0, at + 1)], unpaired: splitMerged(`>query\n${query}${text.slice(at)}`, lengths, ids) };
}

/** drop a merged split's leading all-gap record (another chain's query), falling back to the chain's own query */
function dropLeadingGapRow(a3m, sequence) {
  const nl1 = a3m.indexOf("\n");
  if (nl1 < 0) return a3m;
  const nl2 = a3m.indexOf("\n", nl1 + 1);
  if (nl2 < 0) return a3m;
  if (/[A-Z]/.test(a3m.slice(nl1 + 1, nl2))) return a3m;
  const rest = a3m.slice(nl2 + 1);
  return rest === "" ? `>query\n${sequence}\n` : rest;
}

/** the held chains' alignments (merged, or one each) as one for each protein chain: a copy takes its own chain's rows */
export function spreadOverCopies(a3ms, held, proteins, keepGapRows = false) {
  if (a3ms.length === 0 || (held.length === proteins.length && held.every((chain, i) => chain === proteins[i]))) {
    return a3ms;
  }
  const lengths = held.map((chain) => chain.length), ids = held.map((_, i) => i + 1);
  const own = a3ms.length === held.length ? a3ms
    : splitMerged(a3ms[0], lengths, ids, keepGapRows)
      .map((one, k) => (keepGapRows ? one : dropLeadingGapRow(one, held[k])));
  return proteins.map((chain) => own[held.indexOf(chain)]);
}

/**
 * The file as per-chain texts for `proteins` - `{paired, unpaired}`, one text a protein chain each, `paired` null when
 * the file has no paired block - or null where it is not a ColabFold complex A3M over more than one chain (the caller
 * reads it as it always has). Mirrors af3_export.h's --a3m branch.
 */
export function colabFoldComplex(original, proteins) {
  if (proteins.length < 2 || original[0] !== "#") return null;
  // (a file saved on Windows read as its twin: behind a "\r" its `>101\t102` and `>101` markers were not found and the
  // paired block was read as unpaired rows - colabfold-cpp #115)
  const text = unixLineEnds(original);
  const held = colabFoldChains(text, proteins);
  const split = splitColabFoldA3m(text, held);
  const unpaired = spreadOverCopies(split === null ? [text] : split.unpaired, held, proteins, false);
  if (split === null && unpaired.length === 1) return null;
  return { paired: split === null ? null : spreadOverCopies(split.paired, held, proteins, true), unpaired };
}

/**
 * The sentence for a ColabFold complex A3M handed to ONE chain, or null: its `#<lengths>\t<copies>` line is all that
 * tells it from one chain's alignment (af2_export.h, colabfold-cpp 84a2fcb; colabfold batch.py:1057-1078).
 */
export function colabFoldComplexProblem(text) {
  const match = /^#(\d+)([,\t])(\d+)/.exec(text);
  if (match === null) return null;
  const copies = Number(match[3]);
  if (!(match[2] === "," || (match[2] === "\t" && copies > 1))) return null;
  return "this is a ColabFold complex's alignment: enter each of its chains as its own row to fold it (a chain with"
    + " several copies as that many copies)";
}

/**
 * The same, as the page's per-chain search shape - one unpaired text and (where the file pairs) one row-aligned paired
 * text a protein chain - for `mergeSearchedChains`, which merges an archive's and a search's alignments; or null.
 */
export function colabFoldChainTexts(text, proteins) {
  const complex = colabFoldComplex(text, proteins);
  if (complex === null) return null;
  const lengths = proteins.map((chain) => chain.length), ids = proteins.map((_, i) => i + 1);
  const each = (list, keepGapRows) => (list.length === proteins.length ? list
    : splitMerged(list[0], lengths, ids, keepGapRows));
  return { chainA3ms: each(complex.unpaired, false), pairedA3ms: complex.paired === null ? null : each(complex.paired, true) };
}
