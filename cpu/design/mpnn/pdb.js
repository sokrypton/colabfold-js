// PDB / mmCIF parsing, producing exactly the tensors `Model.encode` expects.
//
// The residue selection follows LigandMPNN's `parse_PDB`: one entry per C-alpha,
// zero-occupancy atoms dropped, and everything that is neither protein nor water
// (ligands, cofactors, ions, nucleic acids) collected as ligand context.

import { ATOM37, ELEMENT_TO_INT, THREE_TO_ONE } from "./constants.js";
import {
  DNA_BACKBONE, naDisplaySequence, NA_ATOMS, NA_RESTYPE_TO_INT, NA_RNA_TO_DNA,
  NA_UNKNOWN, POLYTYPE, PROTEIN_BACKBONE, RNA_BACKBONE,
} from "./na.js";

/** Residues treated as protein even though they carry a non-standard name. */
const EXTRA_PROTEIN = new Set([
  "MSE", "SEC", "PYL", "ASX", "GLX", "UNK",
  "HSD", "HSE", "HSP", "HID", "HIE", "HIP", "CYX", "CSO", "PTR", "SEP", "TPO",
]);
const WATER = new Set(["HOH", "DOD", "WAT", "H2O", "TIP", "TIP3", "SOL"]);
const PROTEIN = new Set([...Object.keys(THREE_TO_ONE), ...EXTRA_PROTEIN]);

const BACKBONE = ["N", "CA", "C", "O"];

/** What a nucleotide contributes to `X`, purely so the renderer can trace it. */
const NUCLEIC_TRACE = ["P", "C1'", "C3'", "O4'"];

/**
 * Copy a residue's named atoms into a strided [L, names.length, 3] array.
 *
 * @param {Float32Array} [mask] set to 1 per present atom, when supplied
 * @returns {number} 1 if every name was present
 */
function fillSlots(res, names, out, mask, i) {
  let complete = 1;
  names.forEach((name, slot) => {
    const atom = res.atoms.get(name);
    if (atom === undefined) {
      complete = 0;
      return;
    }
    const off = (i * names.length + slot) * 3;
    out[off] = atom.x;
    out[off + 1] = atom.y;
    out[off + 2] = atom.z;
    if (mask) mask[i * names.length + slot] = 1;
  });
  return complete;
}

/**
 * Nucleic-acid residue names, as ProDy's `nucleic` selection understands them.
 *
 * These only matter under `nucleicAsResidues`; every other model still sees
 * them as ligand context, which is what LigandMPNN expects.
 */
const NUCLEIC = new Set([
  "DA", "DC", "DG", "DT", "DI", "DU",
  "A", "C", "G", "U", "I", "T",
  "ADE", "CYT", "GUA", "THY", "URA",
  "RA", "RC", "RG", "RU",
  "DA3", "DA5", "DC3", "DC5", "DG3", "DG5", "DT3", "DT5",
  "A3", "A5", "C3", "C5", "G3", "G5", "U3", "U5",
  // An unknown nucleotide as AlphaFold 3 writes one - its backbone and no base, DNA's "DN" and RNA's
  // "N" - which reads as NA-MPNN's unknown DX or RX, the way "UNK" reads as protein's X. Without
  // these a strand being designed from unknowns was dropped from the structure but for the bases
  // it already had.
  "DN", "N",
]);

/** Guess an element symbol from a PDB atom name when the column is blank. */
function elementFromAtomName(name) {
  const trimmed = name.trim();
  if (/^\d/.test(trimmed)) return trimmed.slice(1, 2).toUpperCase();
  const two = trimmed.slice(0, 2).toUpperCase();
  if (ELEMENT_TO_INT[two] !== undefined && trimmed.length > 1 && /[A-Z]/i.test(trimmed[1])) {
    return two;
  }
  return trimmed.slice(0, 1).toUpperCase();
}

/**
 * @typedef {object} RawAtom
 * @property {boolean} hetero
 * @property {string} name
 * @property {string} altLoc
 * @property {string} resName
 * @property {string} chain
 * @property {number} resSeq
 * @property {string} iCode
 * @property {number} x
 * @property {number} y
 * @property {number} z
 * @property {number} occupancy
 * @property {string} element
 */

function isCifSpace(code) {
  return code === 32 || (code >= 9 && code <= 13);
}

function trimCif(s) {
  let a = 0;
  let b = s.length;
  while (a < b && isCifSpace(s.charCodeAt(a))) a += 1;
  while (b > a && isCifSpace(s.charCodeAt(b - 1))) b -= 1;
  return a === 0 && b === s.length ? s : s.slice(a, b);
}

function nextRawLine(text, at) {
  const n = text.length;
  let e = text.indexOf("\n", at.pos);
  if (e < 0) e = n;
  const line = text.slice(at.pos, e);
  at.pos = e < n ? e + 1 : n + 1;
  return line;
}

function isLineStart(text, pos) {
  return pos === 0 || text[pos - 1] === "\n";
}

function readCifTextField(text, raw, at) {
  const parts = [raw.slice(1).replace(/\r$/, "")];
  while (at.pos < text.length) {
    const lineStart = at.pos;
    const next = nextRawLine(text, at);
    if (next[0] === ";") {
      const afterClose = trimCif(next.slice(1));
      if (afterClose !== "" && afterClose[0] !== "#") at.pos = lineStart + 1;
      break;
    }
    parts.push(next.replace(/\r$/, ""));
  }
  return parts.join("\n").trim();
}

function skipCifTextField(text, at) {
  while (at.pos < text.length) {
    const lineStart = at.pos;
    const next = nextRawLine(text, at);
    if (next[0] === ";") {
      const afterClose = trimCif(next.slice(1));
      if (afterClose !== "" && afterClose[0] !== "#") at.pos = lineStart + 1;
      break;
    }
  }
}

function ciStartsWith(s, prefix) {
  if (s.length < prefix.length) return false;
  for (let i = 0; i < prefix.length; i += 1) {
    let a = s.charCodeAt(i);
    let b = prefix.charCodeAt(i);
    if (a >= 65 && a <= 90) a += 32;
    if (b >= 65 && b <= 90) b += 32;
    if (a !== b) return false;
  }
  return true;
}

const ciEq = (s, other) => s.length === other.length && ciStartsWith(s, other);

function isCifKeyword(line, kw) {
  return ciStartsWith(line, kw)
    && (line.length === kw.length || isCifSpace(line.charCodeAt(kw.length)));
}

function isCifLoopTerminator(line) {
  return line[0] === "_"
    || ciStartsWith(line, "data_")
    || ciStartsWith(line, "save_")
    || isCifKeyword(line, "loop_")
    || isCifKeyword(line, "stop_")
    || isCifKeyword(line, "global_");
}

const CIF_NUMBER_RE = /^([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?:\(\d+\)([eE][+-]?\d+)?|([eE][+-]?\d+)(?:\(\d+\))?)?$/;

function parseCifNumber(s) {
  if (!s) return NaN;
  const m = CIF_NUMBER_RE.exec(s);
  if (!m) return NaN;
  const exp = m[2] ?? m[3] ?? "";
  const n = Number(exp ? m[1] + exp : m[1]);
  return Number.isFinite(n) ? n : NaN;
}

function splitCifFields(line) {
  const out = [];
  const n = line.length;
  let i = 0;
  while (i < n) {
    const c = line[i];
    if (isCifSpace(line.charCodeAt(i))) { i += 1; continue; }
    if (c === "#") break;
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close + 1 < n && !isCifSpace(line.charCodeAt(close + 1))) {
        close = line.indexOf(c, close + 1);
      }
      if (close >= 0) {
        out.push(line.slice(i + 1, close));
        i = close + 1;
        continue;
      }
    }
    let j = i;
    while (j < n && !isCifSpace(line.charCodeAt(j))) j += 1;
    out.push(line.slice(i, j));
    i = j;
  }
  return out;
}

function readCifLoopColumns(text, raw, start, at) {
  let k = 0;
  while (k < raw.length && isCifSpace(raw.charCodeAt(k))) k += 1;
  if (!ciEq(raw.slice(k, k + 5), "loop_") || (k + 5 < raw.length && !isCifSpace(raw.charCodeAt(k + 5)))) {
    return null;
  }
  let i = start + k + 5;
  const columns = [];
  while (i < text.length) {
    if (isCifSpace(text.charCodeAt(i))) { i += 1; continue; }
    if (text[i] === "#") {
      const newline = text.indexOf("\n", i);
      i = newline < 0 ? text.length : newline + 1;
      continue;
    }
    if (text[i] !== "_") break;
    const tag = i++;
    while (i < text.length && !isCifSpace(text.charCodeAt(i))) i += 1;
    columns.push(text.slice(tag, i));
  }
  at.pos = i;
  return columns;
}

function nextCifLoop(text, at) {
  while (at.pos < text.length) {
    const start = at.pos;
    const raw = nextRawLine(text, at);
    if (isLineStart(text, start) && raw[0] === ";") { skipCifTextField(text, at); continue; }
    const columns = readCifLoopColumns(text, raw, start, at);
    if (columns !== null) return columns;
  }
  return null;
}

function forEachCifLoopRow(text, at, nCols, onRow) {
  if (nCols <= 0) return;
  const pending = [];
  let cursor = 0;
  while (at.pos < text.length) {
    const start = at.pos;
    const raw = nextRawLine(text, at);
    if (isLineStart(text, start) && raw[0] === ";") {
      pending.push(readCifTextField(text, raw, at));
    } else {
      const line = trimCif(raw);
      if (line === "" || line[0] === "#") continue;
      if (isCifLoopTerminator(line)) {
        at.pos = start;
        break;
      }
      const fields = splitCifFields(line);
      for (let f = 0; f < fields.length; f += 1) pending.push(fields[f]);
    }
    while (pending.length - cursor >= nCols) {
      if (onRow(pending, cursor) === false) return;
      cursor += nCols;
    }
    if (cursor === pending.length) {
      pending.length = 0;
      cursor = 0;
    } else if (cursor >= 1024 && cursor * 2 >= pending.length) {
      pending.copyWithin(0, cursor);
      pending.length -= cursor;
      cursor = 0;
    }
  }
}

function readNextCifValue(text, at) {
  while (at.pos < text.length) {
    const start = at.pos;
    const raw = nextRawLine(text, at);
    if (isLineStart(text, start) && raw[0] === ";") return readCifTextField(text, raw, at);
    const line = trimCif(raw);
    if (line === "" || line[0] === "#") continue;
    if (isCifLoopTerminator(line)) {
      at.pos = start;
      return "";
    }
    const fields = splitCifFields(line);
    return fields[0] ?? "";
  }
  return "";
}

/** @returns {RawAtom[]} */
export function parsePDBAtoms(text) {
  const atoms = [];
  const parseField = (slice) => {
    const trimmed = slice.trim();
    return trimmed === "" ? NaN : Number(trimmed);
  };
  for (const line of text.split("\n")) {
    const isAtom = line.startsWith("ATOM  ");
    const isHet = line.startsWith("HETATM");
    if (!isAtom && !isHet) {
      // Only the first model of a multi-model file is used.
      if (line.startsWith("ENDMDL") && atoms.length > 0) break;
      continue;
    }
    const x = parseField(line.slice(30, 38));
    const y = parseField(line.slice(38, 46));
    const z = parseField(line.slice(46, 54));
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    const occText = line.slice(54, 60).trim();
    const parsedOcc = occText === "" ? 1 : Number(occText);
    const occupancy = Number.isFinite(parsedOcc) ? parsedOcc : 0;
    const element = (line.slice(76, 78).trim() || elementFromAtomName(line.slice(12, 16)))
      .toUpperCase();
    atoms.push({
      hetero: isHet,
      name: line.slice(12, 16).trim(),
      altLoc: line.slice(16, 17).trim(),
      resName: line.slice(17, 20).trim().toUpperCase(),
      chain: line.slice(21, 22).trim() || "A",
      resSeq: parseInt(line.slice(22, 26), 10),
      iCode: line.slice(26, 27).trim(),
      x,
      y,
      z,
      occupancy,
      element,
    });
  }
  return atoms;
}

/** @returns {RawAtom[]} */
export function parseCIFAtoms(text) {
  const atoms = [];
  const at = { pos: 0 };
  for (let columns = nextCifLoop(text, at); columns !== null; columns = nextCifLoop(text, at)) {
    if (columns.length === 0 || !ciStartsWith(columns[0], "_atom_site.")) continue;
    const col = {};
    columns.forEach((c, k) => {
      const lower = c.toLowerCase();
      const where = lower.indexOf("_atom_site.");
      if (where >= 0 && col[lower.slice(where + 11)] === undefined) col[lower.slice(where + 11)] = k;
    });
    const pick = (row, off, key, fallback = "") => (col[key] === undefined ? fallback : row[off + col[key]]);
    const pickPresent = (row, off, key, fallback = "") => {
      if (col[key] === undefined) return fallback;
      const value = row[off + col[key]];
      return value === "" || value === "." || value === "?" ? fallback : value;
    };

    let firstModel = null;
    forEachCifLoopRow(text, at, columns.length, (row, off) => {
      const model = pick(row, off, "pdbx_pdb_model_num", "1");
      if (firstModel === null) firstModel = model;
      if (model !== firstModel) return false;

      const x = parseCifNumber(pick(row, off, "cartn_x", "0"));
      const y = parseCifNumber(pick(row, off, "cartn_y", "0"));
      const z = parseCifNumber(pick(row, off, "cartn_z", "0"));
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return;

      const iCode = pick(row, off, "pdbx_pdb_ins_code", "");
      const altLoc = pick(row, off, "label_alt_id", "");
      const rawOcc = pick(row, off, "occupancy", "1");
      const parsedOcc = rawOcc === "." || rawOcc === "?" || rawOcc === "" ? 1 : parseCifNumber(rawOcc);
      atoms.push({
        hetero: pick(row, off, "group_pdb", "ATOM").toUpperCase() === "HETATM",
        name: pickPresent(row, off, "auth_atom_id", pickPresent(row, off, "label_atom_id", "")),
        altLoc: altLoc === "." || altLoc === "?" ? "" : altLoc,
        resName: pickPresent(row, off, "auth_comp_id", pickPresent(row, off, "label_comp_id", "")).toUpperCase(),
        chain: pickPresent(row, off, "auth_asym_id", pickPresent(row, off, "label_asym_id", "A")),
        resSeq: parseInt(pickPresent(row, off, "auth_seq_id", pickPresent(row, off, "label_seq_id", "")), 10),
        // (the position in the entity's FULL sequence, unresolved residues counted - what an AF3 job's
        // templateIndices index; NaN where the file has none)
        labelSeq: parseInt(pick(row, off, "label_seq_id", "."), 10),
        iCode: iCode === "." || iCode === "?" ? "" : iCode,
        x,
        y,
        z,
        occupancy: Number.isFinite(parsedOcc) ? parsedOcc : 0,
        element: pickPresent(row, off, "type_symbol", "").toUpperCase(),
      });
    });
    return atoms;
  }
  return atoms;
}

/**
 * Modified residue -> the standard residue it stands for.
 *
 * A structure declares its own modifications, and taking that declaration is
 * far more robust than any whitelist: `MODRES` in PDB, and in mmCIF either
 * `_pdbx_struct_mod_residue.parent_comp_id` or `_chem_comp`'s
 * `mon_nstd_parent_comp_id`. Without it a pseudouridine or a
 * 2'-O-methylcytidine -- two of the commonest tRNA and rRNA modifications --
 * simply vanishes from the chain and the neighbour graph bridges the hole.
 *
 * @returns {Map<string, string>}
 */
export function parsePDBModres(text) {
  const out = new Map();
  for (const line of text.split("\n")) {
    // MODRES idCode resName chainID seqNum iCode stdRes comment
    if (!line.startsWith("MODRES")) continue;
    const resName = line.slice(12, 15).trim().toUpperCase();
    const std = line.slice(24, 27).trim().toUpperCase();
    if (resName && std) out.set(resName, std);
  }
  return out;
}

/** The same, from mmCIF. Handles both the loop and the key-value spelling. */
export function parseCIFModres(text) {
  const pairs = [
    ["_pdbx_struct_mod_residue.", "comp_id", "parent_comp_id"],
    ["_chem_comp.", "id", "mon_nstd_parent_comp_id"],
  ];
  const clean = (s) => (s === "" || s === "." || s === "?" ? "" : s.toUpperCase());

  let blockOut = new Map();
  let singles = pairs.map(() => ({}));
  let blockHasAtomSite = false;
  let inBlock = false;
  let firstBlockOut = null;

  const flushSingles = () => {
    for (let p = 0; p < pairs.length; p += 1) {
      const [, idKey, parentKey] = pairs[p];
      if (singles[p][idKey] && singles[p][parentKey]) {
        blockOut.set(singles[p][idKey], singles[p][parentKey]);
      }
    }
  };

  const at = { pos: 0 };
  while (at.pos < text.length) {
    const start = at.pos;
    const raw = nextRawLine(text, at);
    if (isLineStart(text, start) && raw[0] === ";") {
      skipCifTextField(text, at);
      continue;
    }
    const line = trimCif(raw);
    if (line === "" || line[0] === "#") continue;

    if (ciStartsWith(line, "data_")) {
      if (inBlock) {
        flushSingles();
        if (blockHasAtomSite) return blockOut;
        if (firstBlockOut === null) firstBlockOut = blockOut;
        blockOut = new Map();
        singles = pairs.map(() => ({}));
        blockHasAtomSite = false;
      }
      inBlock = true;
      continue;
    }

    const columns = readCifLoopColumns(text, raw, start, at);
    if (columns !== null) {
      inBlock = true;
      if (columns.length === 0) continue;
      const lowerCols = columns.map((c) => c.toLowerCase());
      if (lowerCols[0].startsWith("_atom_site.")) {
        blockHasAtomSite = true;
        continue;
      }
      const match = pairs.find(([prefix]) => lowerCols[0].startsWith(prefix));
      if (!match) continue;
      const [prefix, idKey, parentKey] = match;
      const idAt = lowerCols.indexOf(prefix + idKey);
      const parentAt = lowerCols.indexOf(prefix + parentKey);
      if (idAt < 0 || parentAt < 0) continue;
      forEachCifLoopRow(text, at, columns.length, (row, off) => {
        const id = clean(row[off + idAt]);
        const parent = clean(row[off + parentAt]);
        if (id && parent) blockOut.set(id, parent);
      });
      continue;
    }

    if (line[0] === "_") {
      inBlock = true;
      const fields = splitCifFields(line);
      for (let f = 0; f < fields.length; ) {
        const token = fields[f];
        if (token[0] !== "_") { f += 1; continue; }
        const lower = token.toLowerCase();
        if (lower.startsWith("_atom_site.")) blockHasAtomSite = true;
        const val = f + 1 < fields.length ? fields[f + 1] : null;
        f += val !== null ? 2 : 1;
        for (let p = 0; p < pairs.length; p += 1) {
          const [prefix, idKey, parentKey] = pairs[p];
          if (!lower.startsWith(prefix)) continue;
          const key = lower.slice(prefix.length);
          if (key !== idKey && key !== parentKey) continue;
          const resolved = val !== null ? val : readNextCifValue(text, at);
          singles[p][key] = clean(resolved);
        }
      }
    }
  }

  flushSingles();
  if (blockHasAtomSite) return blockOut;
  return firstBlockOut ?? blockOut;
}

/** @returns {{atoms: RawAtom[], modres: Map<string, string>}} */
export function parseAtoms(text) {
  const looksCIF = /^\s*(data_|#)/i.test(text) || /_atom_site\./i.test(text);
  return looksCIF
    ? { atoms: parseCIFAtoms(text), modres: parseCIFModres(text) }
    : { atoms: parsePDBAtoms(text), modres: parsePDBModres(text) };
}

/**
 * Turn raw atoms into model inputs.
 *
 * @param {string} text  PDB or mmCIF
 * @param {object} [opts]
 * @param {string[]} [opts.chains]  restrict to these chain ids
 * @param {boolean}  [opts.ligands=true] collect heteroatoms as ligand context
 * @returns {{
 *   X: Float32Array, mask: Float32Array, S: Int32Array,
 *   xyz37: Float32Array, xyz37Mask: Float32Array,
 *   residueIdx: Int32Array, chainLabels: Int32Array, L: number,
 *   chainIds: string[], resSeq: Int32Array, iCodes: string[], resNames: string[],
 *   ligandXyz: Float32Array, ligandType: Int32Array, ligandMask: Float32Array,
 *   ligandNames: string[], ligandElements: string[],
 *   chainList: string[], sequence: string,
 * }}
 */
export function structureFromText(text, opts = {}) {
  const wantLigands = opts.ligands !== false;
  // NA-MPNN only: nucleic acids become model positions instead of ligand atoms.
  const nucleicAsResidues = opts.nucleicAsResidues === true;
  const parsed = parseAtoms(text);
  const atoms = parsed.atoms.filter((a) => a.occupancy > 0 && Number.isFinite(a.x));
  const modres = parsed.modres;
  // A declared modification only counts if it resolves to something we know.
  const standsFor = (name) => modres.get(name);
  const isProteinName = (n) => PROTEIN.has(n) || PROTEIN.has(standsFor(n) ?? "");
  const isNucleicName = (n) => NUCLEIC.has(n) || NUCLEIC.has(standsFor(n) ?? "");
  const chainFilter = opts.chains ? new Set(opts.chains) : null;

  /** @type {Map<string, {atoms: Map<string, RawAtom>, meta: RawAtom}>} */
  const residues = new Map();
  const residueOrder = [];
  const ligandAtoms = [];

  for (const atom of atoms) {
    if (chainFilter && !chainFilter.has(atom.chain)) continue;
    if (WATER.has(atom.resName)) continue;

    const isNucleic = nucleicAsResidues && isNucleicName(atom.resName);
    if ((isProteinName(atom.resName) || isNucleic) && !atom.name.startsWith("H")) {
      const key = `${atom.chain}|${atom.resSeq}|${atom.iCode}`;
      let res = residues.get(key);
      if (res === undefined) {
        res = { atoms: new Map(), meta: atom, nucleic: isNucleic };
        residues.set(key, res);
        residueOrder.push(key);
      }
      // First altloc wins, matching the reference's occupancy-filtered selection.
      if (!res.atoms.has(atom.name)) res.atoms.set(atom.name, atom);
    } else if (wantLigands && !isProteinName(atom.resName)) {
      const type = ELEMENT_TO_INT[atom.element];
      // Hydrogen (1) and unrecognised elements (0) are dropped by the reference.
      if (type !== undefined && type !== 1) ligandAtoms.push({ ...atom, type });
    }
  }

  // A residue becomes a model position if it has its reference atom: C-alpha
  // for protein, C1' for a nucleotide. That is `macromolecule_reference_atoms`.
  //
  // A residue admitted only because a MODRES or _chem_comp record vouched for
  // it has to be bonded into a chain as well, following py2Dmol. Otherwise a
  // free nucleotide or a cofactor sitting in a pocket -- exactly the thing
  // LigandMPNN wants as context -- gets absorbed into the polymer because a
  // record somewhere named it. Distances are py2Dmol's chain-break cutoffs.
  const refAtom = (res) => res.atoms.get(res.nucleic ? "C1'" : "CA");
  const withRef = residueOrder.filter((k) => refAtom(residues.get(k)) !== undefined);
  const connected = (k, index) => {
    const res = residues.get(k);
    const declared = !(res.nucleic ? NUCLEIC : PROTEIN).has(res.meta.resName);
    if (!declared) return true;
    const a = refAtom(res);
    const cutoff = res.nucleic ? 7.5 : 5.0;
    for (const other of [withRef[index - 1], withRef[index + 1]]) {
      if (other === undefined) continue;
      const n = residues.get(other);
      if (n.meta.chain !== res.meta.chain) continue;
      const b = refAtom(n);
      if (Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z) <= cutoff) return true;
    }
    return false;
  };
  const kept = withRef.filter(connected);
  const L = kept.length;

  const X = new Float32Array(L * 12);
  // Every atom the reference knows about, for LigandMPNN's side-chain context.
  // Missing atoms stay at the origin with mask 0, as `parse_PDB` leaves them.
  const xyz37 = new Float32Array(L * 37 * 3);
  const xyz37Mask = new Float32Array(L * 37);
  // NA-MPNN's 16 shared backbone slots, and which polymer each residue is.
  const X16 = new Float32Array(L * NA_ATOMS.length * 3);
  const X16Mask = new Float32Array(L * NA_ATOMS.length);
  const polytype = new Int32Array(L);
  const isRNA = new Uint8Array(L);
  const mask = new Float32Array(L);
  const S = new Int32Array(L);
  const resSeq = new Int32Array(L);
  const chainLabels = new Int32Array(L);
  const chainIds = [];
  const iCodes = [];
  const resNames = [];

  const chainList = [];
  const chainIndex = new Map();
  for (const key of kept) {
    const chain = residues.get(key).meta.chain;
    if (!chainIndex.has(chain)) {
      chainIndex.set(chain, chainList.length);
      chainList.push(chain);
    }
  }

  kept.forEach((key, i) => {
    const res = residues.get(key);
    mask[i] = fillSlots(res, BACKBONE, X, null, i);
    fillSlots(res, ATOM37, xyz37, xyz37Mask, i);
    const letter = THREE_TO_ONE[res.meta.resName] ?? "X";
    S[i] = "ACDEFGHIKLMNPQRSTVWYX".indexOf(letter);

    if (nucleicAsResidues && res.nucleic) {
      // The model reads X16, never X -- but the cartoon renderer traces X's
      // C-alpha slot, so give a nucleotide the nearest equivalents and it draws
      // like anything else. Purely cosmetic; nothing downstream of the model
      // sees these.
      fillSlots(res, NUCLEIC_TRACE, X, null, i);
    }

    if (nucleicAsResidues) {
      fillSlots(res, NA_ATOMS, X16, X16Mask, i);
      // Polymer type is decided by which backbone is complete, not by the
      // residue name -- `parse_PDB`'s default branch. RNA is subtracted out of
      // the DNA test because RNA carries every DNA backbone atom as well.
      const has = (names) => names.every((n) => res.atoms.has(n));
      const rna = has(RNA_BACKBONE);
      const dna = !rna && has(DNA_BACKBONE);
      const pp = has(PROTEIN_BACKBONE);
      polytype[i] = pp ? POLYTYPE.PP : rna ? POLYTYPE.RNA : dna ? POLYTYPE.DNA : POLYTYPE.UNK;
      isRNA[i] = res.atoms.has("O2'") ? 1 : 0;
      // `mask = protein_mask + dna_mask + rna_mask`: a residue with no complete
      // backbone of any kind is masked out entirely.
      mask[i] = polytype[i] === POLYTYPE.UNK ? 0 : 1;
      // NA-MPNN indexes residues in its own order, and with the default shared
      // tokens an RNA base is stored as the corresponding DNA one.
      const unknown = polytype[i] === POLYTYPE.DNA ? NA_UNKNOWN.DNA
        : polytype[i] === POLYTYPE.RNA ? NA_UNKNOWN.RNA : NA_UNKNOWN.PP;
      const token = NA_RESTYPE_TO_INT[res.meta.resName];
      S[i] = token === undefined ? unknown : (NA_RNA_TO_DNA.get(token) ?? token);
    }

    resSeq[i] = res.meta.resSeq;
    chainIds.push(res.meta.chain);
    chainLabels[i] = chainIndex.get(res.meta.chain);
    iCodes.push(res.meta.iCode);
    resNames.push(res.meta.resName);
  });

  const ligandXyz = new Float32Array(ligandAtoms.length * 3);
  const ligandType = new Int32Array(ligandAtoms.length);
  const ligandMask = new Float32Array(ligandAtoms.length).fill(1);
  ligandAtoms.forEach((atom, i) => {
    ligandXyz[i * 3] = atom.x;
    ligandXyz[i * 3 + 1] = atom.y;
    ligandXyz[i * 3 + 2] = atom.z;
    ligandType[i] = atom.type;
  });

  return {
    X, mask, S, L, xyz37, xyz37Mask,
    // Only populated under `nucleicAsResidues`, where `S` and `sequence` also
    // switch to NA-MPNN's 33-letter alphabet -- the structure object belongs to
    // one model family at a time, so the caller re-parses when it switches.
    X16, X16Mask, polytype, isRNA, nucleicAsResidues,
    residueIdx: renumber(resSeq),
    chainLabels, chainIds, resSeq, iCodes, resNames, chainList,
    ligandXyz, ligandType, ligandMask,
    ligandNames: ligandAtoms.map((a) => a.name),
    ligandElements: ligandAtoms.map((a) => a.element),
    // Grouping atoms into ligands wants these separately; there used to be a
    // packed `"BTN A300"` label as well, which nothing ever read.
    ligandChains: ligandAtoms.map((a) => a.chain),
    ligandResSeq: ligandAtoms.map((a) => a.resSeq),
    ligandResNames: ligandAtoms.map((a) => a.resName),
    sequence: nucleicAsResidues
      ? naDisplaySequence(S, isRNA)
      : [...S].map((v) => "ACDEFGHIKLMNPQRSTVWYX"[v]).join(""),
  };
}

/**
 * Residue numbering used by the relative-position encoding.
 *
 * Repeated residue numbers (insertion codes) are pushed apart by a running
 * counter that is never reset, exactly as `featurize` does.
 */
export function renumber(resSeq) {
  const out = new Int32Array(resSeq.length);
  let count = 0;
  let prev = -100000;
  for (let i = 0; i < resSeq.length; i++) {
    if (prev === resSeq[i]) count += 1;
    out[i] = resSeq[i] + count;
    prev = resSeq[i];
  }
  return out;
}

/** Fetch a structure from the RCSB PDB, preferring mmCIF. */
export async function fetchPDB(id, { signal } = {}) {
  const code = id.trim().toUpperCase();
  const urls = code.length === 4
    ? [`https://files.rcsb.org/download/${code}.cif`,
       `https://files.rcsb.org/download/${code}.pdb`]
    : [`https://alphafold.ebi.ac.uk/files/AF-${code}-F1-model_v4.pdb`];
  let lastError;
  for (const url of urls) {
    try {
      const response = await fetch(url, { signal });
      if (response.ok) return await response.text();
      lastError = new Error(`${response.status} ${url}`);
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError ?? new Error(`could not fetch ${id}`);
}
