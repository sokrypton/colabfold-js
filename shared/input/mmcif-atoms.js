/**
 * The `_atom_site` loop of an mmCIF file, read into one record per atom.
 *
 * The page's one mmCIF reader: fold/input/template-source.js parses an uploaded or
 * fetched template with it. Only the first model is kept, and a field the file
 * does not carry falls back to its label_* twin or a neutral default.
 *
 * PROVENANCE: copied from sokrypton/mpnn's `mpnn/pdb.js` (`parseCIFAtoms`, at
 * commit a80942f), which this tree mirrored whole while a design page used
 * ProteinMPNN. The page needed only this function, so the
 * mirror went (2026-11-16) and this is no longer kept in step with upstream. Its line reading is colabfold-cpp
 * templates.h's since #137, which it is held to byte for byte by LocalFold's test:featurise.
 * One local addition: `labelSeq`, the position in the entity's full sequence
 * that an AF3 job's templateIndices count.
 */

/**
 * @typedef {object} RawAtom
 * @property {boolean} hetero
 * @property {string} name
 * @property {string} altLoc
 * @property {string} resName
 * @property {string} chain
 * @property {number} resSeq
 * @property {number} labelSeq
 * @property {string} iCode
 * @property {number} x
 * @property {number} y
 * @property {number} z
 * @property {number} occupancy
 * @property {string} element
 */

// The reader is colabfold-cpp templates.h's (cif_detail) line for line, so an uploaded template reads the same atoms on the
// page and natively: one pass over the text, no regular expression, ASCII whitespace as C's isspace (colabfold-cpp #137),
// and a CIF semicolon text field skipped whole wherever a loop is looked for (#138).
const isSpace = (code) => code === 32 || (code >= 9 && code <= 13);

function trimView(s) {
  let a = 0, b = s.length;
  while (a < b && isSpace(s.charCodeAt(a))) a += 1;
  while (b > a && isSpace(s.charCodeAt(b - 1))) b -= 1;
  return a === 0 && b === s.length ? s : s.slice(a, b);
}

/** the line at `at.pos`, untrimmed, `at.pos` past it (past the end, n + 1, after the last) */
function nextRawLine(text, at) {
  const n = text.length;
  let e = text.indexOf("\n", at.pos);
  if (e < 0) e = n;
  const line = text.slice(at.pos, e);
  at.pos = e < n ? e + 1 : n + 1;
  return line;
}

/** past a CIF 1.1 semicolon text field whose opening column-1 `;` line was just read */
function skipTextField(text, at) {
  while (at.pos <= text.length) {
    if (nextRawLine(text, at)[0] === ";") break;
  }
}

function lowerAscii(code) {
  return code >= 65 && code <= 90 ? code + 32 : code;
}

function ciStartsWith(s, prefix) {
  if (s.length < prefix.length) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    if (lowerAscii(s.charCodeAt(i)) !== lowerAscii(prefix.charCodeAt(i))) return false;
  }
  return true;
}

const ciEq = (s, other) => s.length === other.length && ciStartsWith(s, other);

function isLoopTerminator(line) {
  return line === "" || line[0] === "#" || line[0] === "_" || ciStartsWith(line, "loop_") || ciStartsWith(line, "data_")
    || ciStartsWith(line, "stop_") || ciStartsWith(line, "global_") || ciStartsWith(line, "save_");
}

/**
 * One mmCIF row's values: a quoted value ends at its matching quote followed by whitespace or the line's end, so a quoted
 * name with an embedded prime ('C1'') stays whole; an unquoted value keeps its primes.
 */
function splitFields(line) {
  const out = [];
  const n = line.length;
  let i = 0;
  while (i < n) {
    const c = line[i];
    if (isSpace(line.charCodeAt(i))) { i += 1; continue; }
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close + 1 < n && !isSpace(line.charCodeAt(close + 1))) close = line.indexOf(c, close + 1);
      if (close >= 0) {
        out.push(line.slice(i + 1, close));
        i = close + 1;
        continue;
      }
    }
    let j = i;
    while (j < n && !isSpace(line.charCodeAt(j))) j += 1;
    out.push(line.slice(i, j));
    i = j;
  }
  return out;
}

/** a loop's column names, read from `at.pos`; `at.pos` left at the first line that is not one */
function loopColumns(text, at) {
  const columns = [];
  while (at.pos <= text.length) {
    const saved = at.pos;
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") { at.pos = saved; break; }
    const h = trimView(raw);
    if (h === "" || h[0] !== "_") { at.pos = saved; break; }
    let sp = 0;
    while (sp < h.length && !isSpace(h.charCodeAt(sp))) sp += 1;
    columns.push(h.slice(0, sp));
  }
  return columns;
}

/** the next `loop_` line's columns from `at.pos` (a text field skipped on the way), or null at the end */
function nextLoop(text, at) {
  while (at.pos <= text.length) {
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") { skipTextField(text, at); continue; }
    if (ciEq(trimView(raw), "loop_")) return loopColumns(text, at);
  }
  return null;
}

/**
 * The data_ block that holds the first _atom_site loop (all of the text when it has no data_ header, or no such loop):
 * the block a template's sequence tables are read from, not another entry's in the same file (colabfold-cpp #138).
 */
export function firstAtomSiteBlock(text) {
  const n = text.length, at = { pos: 0 };
  let blockStart = 0, found = false;
  while (at.pos <= n) {
    const lineStart = at.pos;
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") { skipTextField(text, at); continue; }
    const line = trimView(raw);
    if (ciStartsWith(line, "data_")) {
      if (found) return text.slice(blockStart, lineStart);
      blockStart = lineStart;
      continue;
    }
    if (found || !ciEq(line, "loop_")) continue;
    const columns = loopColumns(text, at);
    if (columns.length > 0 && columns[0].startsWith("_atom_site.")) found = true;
  }
  return found ? text.slice(blockStart) : text;
}

/**
 * An mmCIF coordinate or occupancy, as colabfold-cpp templates.h cif_detail::parseFloat (af4b0f6): `?`, `.` and an
 * empty value are NaN; a standard uncertainty after the mantissa is dropped ("1.23(4)" is 1.23, never 1.234); a value
 * that is not a number - "0x10", "3.5xyz", "1(2)3" - is refused rather than read as its leading digits, and an
 * infinite one is NaN.
 */
export function cifNumber(value) {
  const sv = trimView(value);
  if (sv === "" || sv === "?" || sv === ".") return NaN;
  const n = sv.length;
  let num = "", i = 0;
  const digits = () => { let k = 0; while (i < n && sv[i] >= "0" && sv[i] <= "9") { num += sv[i]; i += 1; k += 1; } return k; };
  if (sv[0] === "+" || sv[0] === "-") { num += sv[i]; i += 1; }
  const body = i;
  let seen = digits();
  if (i < n && sv[i] === ".") { num += sv[i]; i += 1; seen += digits(); }
  let ok = seen > 0;
  if (ok && i < n && sv[i] === "(") {
    let k = i + 1;
    while (k < n && sv[k] >= "0" && sv[k] <= "9") k += 1;
    ok = k > i + 1 && k < n && sv[k] === ")";
    i = k + 1;
  }
  if (ok && i < n && (sv[i] === "e" || sv[i] === "E")) {
    num += sv[i]; i += 1;
    if (i < n && (sv[i] === "+" || sv[i] === "-")) { num += sv[i]; i += 1; }
    ok = digits() > 0;
  }
  if (ok && i === n) {
    const v = Number(num);
    return Number.isFinite(v) ? v : NaN;
  }
  const word = sv.slice(body).toLowerCase();
  if (word === "nan" || word === "inf" || word === "infinity") return NaN;
  throw new Error(`invalid mmCIF coordinate or occupancy: ${sv}`);
}

/**
 * Whether a block has an actual `_entity_poly_seq.*` or `_pdbx_poly_seq_scheme.*` tag line - not one inside a comment,
 * a quoted value or a semicolon text field (colabfold-cpp templates.h hasPolySeqTag, af4b0f6).
 */
export function hasPolySeqTag(block) {
  const at = { pos: 0 };
  while (at.pos <= block.length) {
    const raw = nextRawLine(block, at);
    if (raw[0] === ";") { skipTextField(block, at); continue; }
    let line = trimView(raw);
    if (ciStartsWith(line, "loop_") && line.length > 5 && isSpace(line.charCodeAt(5))) line = trimView(line.slice(5));
    if (ciStartsWith(line, "_entity_poly_seq.") || ciStartsWith(line, "_pdbx_poly_seq_scheme.")) return true;
  }
  return false;
}

/**
 * The first `_atom_site` loop's first model - the reading stops there, a later block's atoms are not this structure's.
 * @returns {RawAtom[]}
 */
export function parseCIFAtoms(text) {
  const atoms = [];
  const at = { pos: 0 };
  for (let columns = nextLoop(text, at); columns !== null; columns = nextLoop(text, at)) {
    if (columns.length === 0 || !columns[0].startsWith("_atom_site.")) continue;
    const col = {};
    columns.forEach((c, k) => {
      const where = c.indexOf("_atom_site.");
      if (where >= 0 && col[c.slice(where + 11)] === undefined) col[c.slice(where + 11)] = k;
    });
    const pick = (row, key, fallback = "") => (col[key] === undefined ? fallback : row[col[key]]);

    let firstModel = null;
    while (at.pos <= text.length) {
      const line = trimView(nextRawLine(text, at));
      if (isLoopTerminator(line)) break;
      const row = splitFields(line);
      if (row.length === 0 || row.length < columns.length) continue;

      const model = pick(row, "pdbx_PDB_model_num", "1");
      if (firstModel === null) firstModel = model;
      if (model !== firstModel) break;

      const iCode = pick(row, "pdbx_PDB_ins_code", "");
      const altLoc = pick(row, "label_alt_id", "");
      atoms.push({
        hetero: pick(row, "group_PDB", "ATOM") === "HETATM",
        name: pick(row, "auth_atom_id", pick(row, "label_atom_id", "")),
        altLoc: altLoc === "." || altLoc === "?" ? "" : altLoc,
        resName: pick(row, "auth_comp_id", pick(row, "label_comp_id", "")).toUpperCase(),
        chain: pick(row, "auth_asym_id", pick(row, "label_asym_id", "A")),
        resSeq: parseInt(pick(row, "auth_seq_id", pick(row, "label_seq_id", "0")), 10),
        // (the position in the entity's FULL sequence, unresolved residues counted - what an AF3 job's
        // templateIndices index; NaN where the file has none)
        labelSeq: parseInt(pick(row, "label_seq_id", "."), 10),
        iCode: iCode === "." || iCode === "?" ? "" : iCode,
        x: cifNumber(pick(row, "Cartn_x", "0")),
        y: cifNumber(pick(row, "Cartn_y", "0")),
        z: cifNumber(pick(row, "Cartn_z", "0")),
        occupancy: cifNumber(pick(row, "occupancy", "1")) || 0,
        element: pick(row, "type_symbol", "").toUpperCase(),
        entity: pick(row, "label_entity_id", ""),
      });
    }
    return atoms;
  }
  return atoms;
}

/**
 * `_entity_poly_seq`: each entity's whole sequence, unresolved residues included - {entity: [[num, monId]]}, the first
 * monomer where a position is heterogeneous. AlphaFold 3's template reader takes this sequence, not only the residues the
 * structure has atoms for (fold/input/template-source.js residuesFromCif, policy.wholeSequence); cpp templates.h parseCifPolySeq
 * is its twin. A `num` that is not a whole number from 1 within int32 is skipped (colabfold-cpp #136).
 * @returns {Map<string, Array<[number, string]>>}
 */
export function parseCIFPolySeq(text) {
  const out = new Map();
  const at = { pos: 0 };
  for (let columns = nextLoop(text, at); columns !== null; columns = nextLoop(text, at)) {
    if (columns.length === 0 || !columns[0].startsWith("_entity_poly_seq.")) continue;
    const ce = columns.lastIndexOf("_entity_poly_seq.entity_id"), cn = columns.lastIndexOf("_entity_poly_seq.num");
    const cm = columns.lastIndexOf("_entity_poly_seq.mon_id");
    if (ce < 0 || cn < 0 || cm < 0) continue;
    const seen = new Set();
    while (at.pos <= text.length) {
      const saved = at.pos;
      const line = trimView(nextRawLine(text, at));
      // (the terminator is read again by nextLoop: a `loop_` straight after this one was skipped - af4b0f6)
      if (isLoopTerminator(line)) { if (saved < text.length) at.pos = saved; break; }
      const row = splitFields(line);
      if (row.length < columns.length) continue;
      const num = parseInt(row[cn], 10);
      if (!Number.isFinite(num) || num < 1 || num > 2147483647) continue;
      if (seen.has(`${row[ce]} ${num}`)) continue;
      seen.add(`${row[ce]} ${num}`);
      if (!out.has(row[ce])) out.set(row[ce], []);
      out.get(row[ce]).push([num, row[cm].toUpperCase()]);
    }
  }
  return out;
}
