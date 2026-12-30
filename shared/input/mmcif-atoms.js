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
  const n = text.length;
  let closed = false;
  while (at.pos <= n) {
    const lineStart = at.pos;
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") {
      if (raw.length > 1 && !isSpace(raw.charCodeAt(1)) && raw[1] !== "#") {
        throw new Error("invalid mmCIF text field terminator");
      }
      closed = true;
      const tail = trimView(raw.slice(1));
      if (tail !== "" && tail[0] !== "#" && (lineStart + 1 >= n || text[lineStart + 1] !== ";")) {
        at.pos = lineStart + 1;
      }
      break;
    }
  }
  if (!closed) throw new Error("unterminated mmCIF text field");
}

/** read a CIF 1.1 semicolon text field whose opening column-1 `;` line was just read */
function readTextField(text, rawLine, at) {
  const stripCr = (s) => (s.length > 0 && s.charCodeAt(s.length - 1) === 13 ? s.slice(0, -1) : s);
  let value = stripCr(rawLine.slice(1));
  const n = text.length;
  let closed = false;
  let afterCloseRaw = "";
  let afterClosePos = at.pos;
  while (at.pos <= n) {
    const closeStart = at.pos;
    const next = nextRawLine(text, at);
    if (next[0] === ";") {
      if (next.length > 1 && !isSpace(next.charCodeAt(1)) && next[1] !== "#") {
        throw new Error("invalid mmCIF text field terminator");
      }
      closed = true;
      afterCloseRaw = next.slice(1);
      afterClosePos = closeStart + 1;
      break;
    }
    value += "\n" + stripCr(next);
  }
  if (!closed) throw new Error("unterminated mmCIF text field");
  return { value: trimView(value), afterCloseRaw, afterClosePos };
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

const isKeyword = (line, kw) =>
  ciStartsWith(line, kw) && (line.length === kw.length || isSpace(line.charCodeAt(kw.length)));

function isLoopTerminator(line) {
  return line !== "" && (line[0] === "_" || isKeyword(line, "loop_") || isKeyword(line, "stop_")
    || isKeyword(line, "global_") || ciStartsWith(line, "data_") || ciStartsWith(line, "save_"));
}

function parseStrictInt(value) {
  const s = trimView(value);
  if (s === "") return NaN;
  let i = s[0] === "+" || s[0] === "-" ? 1 : 0;
  if (i === s.length) return NaN;
  for (; i < s.length; i += 1) {
    const c = s.charCodeAt(i);
    if (c < 48 || c > 57) return NaN;
  }
  return Number(s);
}

/**
 * Walk quote-aware CIF tokens on one physical line, calling `onToken(token, startOffset, quoted)`.
 * Stops at an unquoted `#` comment or when `onToken` returns `false`.
 */
function forEachLineToken(line, onToken) {
  const n = line.length;
  let i = 0;
  while (i < n) {
    if (isSpace(line.charCodeAt(i))) { i += 1; continue; }
    const c = line[i];
    if (c === "#") break;
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close + 1 < n && !isSpace(line.charCodeAt(close + 1))) close = line.indexOf(c, close + 1);
      if (close >= 0) {
        if (onToken(line.slice(i + 1, close), i, true) === false) break;
        i = close + 1;
        continue;
      }
    }
    let j = i;
    while (j < n && !isSpace(line.charCodeAt(j))) j += 1;
    if (onToken(line.slice(i, j), i, false) === false) break;
    i = j;
  }
}

/**
 * One mmCIF loop-body line's values: stops before any unquoted CIF 1.1 terminator (`_tag`, `loop_`, `stop_`,
 * `global_`, `data_*`, `save_*`) and returns its offset within `line` so the caller can rewind `at.pos` to it.
 */
function scanLoopLine(line) {
  const fields = [];
  let terminatorAt = -1;
  forEachLineToken(line, (tok, offset, quoted) => {
    if (!quoted && isLoopTerminator(tok)) {
      terminatorAt = offset;
      return false;
    }
    fields.push(tok);
    return true;
  });
  return { fields, terminatorAt };
}

/**
 * STAR loop headers are whitespace-separated tokens, not one tag per line (colabfold-cpp cif_lines.h loopColumns).
 * Returns the column names when `raw` begins a `loop_` header, leaving `at.pos` at the first value (even on the same
 * line), or null otherwise.
 */
function loopColumns(text, raw, lineStart, at) {
  const line = trimView(raw);
  if (!isKeyword(line, "loop_")) return null;
  const n = text.length;
  let lead = 0;
  while (lead < raw.length && isSpace(raw.charCodeAt(lead))) lead += 1;
  let i = lineStart + lead + 5;
  const columns = [];
  while (i < n) {
    if (isSpace(text.charCodeAt(i))) { i += 1; continue; }
    if (text[i] === "#") {
      const nl = text.indexOf("\n", i);
      i = nl < 0 ? n : nl + 1;
      continue;
    }
    if (text[i] !== "_") break;
    const tag = i;
    i += 1;
    while (i < n && !isSpace(text.charCodeAt(i))) i += 1;
    columns.push(text.slice(tag, i));
  }
  // Only a column-one semicolon starts a text field. Retain its leading space otherwise.
  at.pos = i < n && text[i] === ";" && i > 0 && text[i - 1] !== "\n" ? i - 1 : i;
  return columns;
}

/** the next `loop_` header's columns from `at.pos` (text fields skipped on the way), or null at the end */
function nextLoop(text, at) {
  while (at.pos <= text.length) {
    const lineStart = at.pos;
    const raw = nextRawLine(text, at);
    if (raw[0] === ";") { skipTextField(text, at); continue; }
    let loopAt = -1;
    forEachLineToken(raw, (tok, offset, quoted) => {
      if (!quoted && ciEq(tok, "loop_")) { loopAt = offset; return false; }
      return true;
    });
    if (loopAt >= 0) {
      const columns = loopColumns(text, raw.slice(loopAt), lineStart + loopAt, at);
      if (columns !== null) return columns;
    }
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
    let splitEnd = -1;
    let loopAt = -1;
    forEachLineToken(raw, (tok, offset, quoted) => {
      if (quoted) return true;
      if (ciStartsWith(tok, "data_")) {
        if (found) { splitEnd = lineStart + offset; return false; }
        blockStart = lineStart + offset;
        return true;
      }
      if (!found && ciEq(tok, "loop_")) {
        loopAt = offset;
        return false;
      }
      return true;
    });
    if (splitEnd >= 0) return text.slice(blockStart, splitEnd);
    if (!found && loopAt >= 0) {
      const columns = loopColumns(text, raw.slice(loopAt), lineStart + loopAt, at);
      if (columns !== null && columns.length > 0 && ciStartsWith(columns[0], "_atom_site.")) found = true;
    }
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
    let matched = false;
    forEachLineToken(raw, (tok, _offset, quoted) => {
      if (!quoted && (ciStartsWith(tok, "_entity_poly_seq.") || ciStartsWith(tok, "_pdbx_poly_seq_scheme."))) {
        matched = true;
        return false;
      }
      return true;
    });
    if (matched) return true;
  }
  return false;
}

/**
 * Walk complete rows of a `loop_` body from `at.pos`, handling blank lines, `#` comments, `;...;` text fields,
 * rows wrapped across lines, and multiple rows per line. Calls `onRow(pending, head)` for each complete row and
 * stops if `onRow` returns `false`. Rewinds `at.pos` to the terminator so callers scanning subsequent loops see it.
 */
function forEachLoopRow(text, at, ncols, onRow) {
  const n = text.length;
  const pending = [];
  let head = 0;
  while (at.pos <= n) {
    const saved = at.pos;
    const raw = nextRawLine(text, at);
    let stopAfterFlush = false;
    if (raw[0] === ";") {
      const { value, afterCloseRaw, afterClosePos } = readTextField(text, raw, at);
      pending.push(value);
      const { fields, terminatorAt } = scanLoopLine(afterCloseRaw);
      for (const field of fields) pending.push(field);
      if (terminatorAt >= 0) {
        if (afterClosePos + terminatorAt < n) at.pos = afterClosePos + terminatorAt;
        stopAfterFlush = true;
      }
    } else {
      const { fields, terminatorAt } = scanLoopLine(raw);
      for (const field of fields) pending.push(field);
      if (terminatorAt >= 0) {
        if (saved + terminatorAt < n) at.pos = saved + terminatorAt;
        stopAfterFlush = true;
      } else if (fields.length === 0) {
        continue;
      }
    }
    let stopLoop = false;
    while (pending.length - head >= ncols) {
      if (onRow(pending, head) === false) { stopLoop = true; break; }
      head += ncols;
    }
    if (stopLoop) break;
    if (head === pending.length) { pending.length = 0; head = 0; }
    else if (head >= 256) { pending.splice(0, head); head = 0; }
    if (stopAfterFlush) break;
  }
}

/**
 * The first `_atom_site` loop's first model - the reading stops there, a later block's atoms are not this structure's.
 * @returns {RawAtom[]}
 */
export function parseCIFAtoms(text) {
  const atoms = [];
  const at = { pos: 0 };
  for (let columns = nextLoop(text, at); columns !== null; columns = nextLoop(text, at)) {
    if (columns.length === 0 || !ciStartsWith(columns[0], "_atom_site.")) continue;
    const col = Object.create(null);
    columns.forEach((c, k) => {
      const lower = c.toLowerCase();
      if (lower.startsWith("_atom_site.")) {
        const key = lower.slice(11);
        if (col[key] === undefined) col[key] = k;
      }
    });
    const pick = (row, off, key, fallback = "") => (col[key] === undefined ? fallback : row[off + col[key]]);
    const pickPresent = (row, off, key, fallback = "") => {
      if (col[key] === undefined) return fallback;
      const v = trimView(row[off + col[key]]);
      return v === "" || v === "." || v === "?" ? fallback : v;
    };

    let firstModel = null;
    forEachLoopRow(text, at, columns.length, (row, off) => {
      const model = pick(row, off, "pdbx_pdb_model_num", "1");
      if (firstModel === null) firstModel = model;
      if (model !== firstModel) return false;

      const iCode = trimView(pick(row, off, "pdbx_pdb_ins_code", ""));
      const altLoc = trimView(pick(row, off, "label_alt_id", ""));
      atoms.push({
        hetero: pick(row, off, "group_pdb", "ATOM").toUpperCase() === "HETATM",
        name: pickPresent(row, off, "auth_atom_id", pickPresent(row, off, "label_atom_id", "")),
        altLoc: altLoc === "." || altLoc === "?" ? "" : altLoc,
        resName: pickPresent(row, off, "auth_comp_id", pickPresent(row, off, "label_comp_id", "")).toUpperCase(),
        chain: pickPresent(row, off, "auth_asym_id", pickPresent(row, off, "label_asym_id", "A")),
        resSeq: parseInt(pickPresent(row, off, "auth_seq_id", pickPresent(row, off, "label_seq_id", "0")), 10),
        // (the position in the entity's FULL sequence, unresolved residues counted - what an AF3 job's
        // templateIndices index; NaN where the file has none)
        labelSeq: parseStrictInt(pick(row, off, "label_seq_id", ".")),
        iCode: iCode === "." || iCode === "?" ? "" : iCode,
        x: cifNumber(pick(row, off, "cartn_x", "?")),
        y: cifNumber(pick(row, off, "cartn_y", "?")),
        z: cifNumber(pick(row, off, "cartn_z", "?")),
        occupancy: cifNumber(pick(row, off, "occupancy", "1")) || 0,
        element: pick(row, off, "type_symbol", "").toUpperCase(),
        entity: pickPresent(row, off, "label_entity_id", ""),
      });
      return true;
    });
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
    if (columns.length === 0 || !ciStartsWith(columns[0], "_entity_poly_seq.")) continue;
    let ce = -1, cn = -1, cm = -1;
    for (let k = 0; k < columns.length; k += 1) {
      if (ciEq(columns[k], "_entity_poly_seq.entity_id")) ce = k;
      if (ciEq(columns[k], "_entity_poly_seq.num")) cn = k;
      if (ciEq(columns[k], "_entity_poly_seq.mon_id")) cm = k;
    }
    if (ce < 0 || cn < 0 || cm < 0) continue;
    const seen = new Set();
    forEachLoopRow(text, at, columns.length, (row, off) => {
      const num = parseStrictInt(row[off + cn]);
      if (!Number.isInteger(num) || num < 1 || num > 2147483647) return true;
      const ent = row[off + ce];
      const key = `${ent}\u0000${num}`;
      if (seen.has(key)) return true;
      seen.add(key);
      if (!out.has(ent)) out.set(ent, []);
      out.get(ent).push([num, row[off + cm].toUpperCase()]);
      return true;
    });
  }
  return out;
}
