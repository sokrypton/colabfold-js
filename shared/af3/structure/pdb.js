/**
 * AlphaFold 3's batch as a PDB: the residue tables, the dense layout's atom names and elements, and the writer -
 * out of webgpu/af3/fold.js (which re-exports them), so a featuriser and the CUDA port's exporters take it without the
 * WebGPU fold behind it.
 */
import { ELEMENT_SYMBOLS } from "../featurise/ccd-component.js";

export const THREE_LETTER = {
  A: "ALA", R: "ARG", N: "ASN", D: "ASP", C: "CYS", Q: "GLN", E: "GLU", G: "GLY",
  H: "HIS", I: "ILE", L: "LEU", K: "LYS", M: "MET", F: "PHE", P: "PRO", S: "SER",
  T: "THR", W: "TRP", Y: "TYR", V: "VAL",
};

/**
 * ...and back, which reading a template needs.
 *
 * 🔴 INVERTED RATHER THAN WRITTEN OUT, so the two directions cannot disagree.
 * A second table would be twenty more lines that have to be edited together
 * with this one, and the failure of getting one wrong is a residue silently
 * becoming UNK - a four-atom blank the model folds around.
 */
export const ONE_LETTER = Object.fromEntries(
  Object.entries(THREE_LETTER).map(([one, three]) => [three, one]));

/**
 * The element symbol for an atomic number.
 *
 * 🔴 THIS WAS FOUR ENTRIES - C, N, O, S - AND EVERYTHING ELSE FELL THROUGH TO
 * CARBON. Right for a protein, which has nothing else, and wrong for most
 * ligands: across a corpus of 51 distinct hetero components, TWENTY-EIGHT carry
 * an element it dropped. Every phosphate-bearing ligand (P), every heme (FE),
 * and every metal ion - a magnesium written as a carbon atom.
 *
 * It costs twice over, because a viewer with no CONECT records derives a
 * ligand's bonds from the DISTANCE between atoms of known elements: a
 * disulfide at 2.05 A read as C-C (whose ceiling is 1.8) vanishes, and a P-O
 * at 1.63 read as C-O survives its 1.65 ceiling by two hundredths.
 *
 * ccd-component.js already had the full list, indexed the same way, so this is
 * one question with one answer rather than a second short table beside it.
 */
function elementSymbol(atomicNumber) {
  return ELEMENT_SYMBOLS[atomicNumber - 1] ?? "C";
}

/** The four-character atom name AF3 stores as codes offset by 32. */
export function atomName(nameChars, slot) {
  let name = "";
  for (let character = 0; character < 4; character += 1) {
    const code = nameChars[slot * 4 + character];
    if (code > 0) name += String.fromCharCode(code + 32);
  }
  return name.trim();
}

/**
 * A PDB from the dense atom layout, with pLDDT in the B-factor column so the
 * viewer can colour by it.
 *
 * 🔴 AND A HEADER ONLY WHERE ONE IS PASSED, WHICH IS WHAT MAKES IT SAFE TO ADD.
 * This wrote no REMARK at all, so a file saved from the page named neither the
 * model that produced it nor the quantity in its B-factor column - seven
 * families share this writer, and the AlphaFold 2 path beside it has carried a
 * provenance REMARK since it was written. The header is a CALLER's, because the
 * caller that knows which checkpoint ran is the page, and because three tests
 * and several tools read this output in file order: emitting a line they did
 * not ask for would change what every one of them parses.
 *
 * 🔴 AND A LINK RECORD FOR EVERY BOND THE JOB DECLARED (`options.links`, expandEntities' `bonds`: a crosslinker to
 * the two lysines it joined, a covalent inhibitor to its cysteine, a Bond row). CONECT cannot carry one - it names
 * serials, and a viewer that draws a protein residue as one position has no position for its NZ until the side chain
 * is shown - so the bond fell off the picture and the bridge sat beside the residues it joins. LINK names residue and
 * atom, which py2Dmol keeps until the side chain exists and opens the side chain for. A CALLER's, like the header:
 * only the page knows which bonds the job declared, and the featuriser's batch is exported field by field.
 */
export function toPdb(batch, positions, plddt, options = {}) {
  // 🔴 ONE TEMPLATE A BATCH, BECAUSE A TRAJECTORY IS 25 FILES OF THE SAME
  // RECORDS. Everything in an ATOM line but the coordinates and the B-factor -
  // serial, name, residue, chain, element, TER, CONECT - is fixed by the batch,
  // and it was rebuilt for every frame: 26 PDBs after each AF3 fold, ~100 ms at
  // 255 residues on the critical path, doubled on a Colab runtime's CPU.
  const { records, conect } = pdbTemplate(batch, options.chainIds);
  const lines = [];
  // ...first, before any coordinate record: a reader that stops at the first
  // ATOM never sees anything written after one, and most readers do.
  for (const text of options.remark ?? []) lines.push(`REMARK   1 ${text}`);
  for (const line of linkRecords(records, options.links)) lines.push(line);
  for (const record of records) {
    if (record === "TER") { lines.push("TER"); continue; }
    const { slot, head, tail } = record;
    const confidence = plddt ? plddt[slot] : 0;
    lines.push(head
      + positions[slot * 3].toFixed(3).padStart(8)
      + positions[slot * 3 + 1].toFixed(3).padStart(8)
      + positions[slot * 3 + 2].toFixed(3).padStart(8)
      + "  1.00" + confidence.toFixed(2).padStart(6) + tail);
  }
  for (const line of conect) lines.push(line);
  lines.push("END");
  return lines.join("\n");
}

const PDB_TEMPLATES = new WeakMap();

// Each token's chain as the job names it: rf3 groups a ligand and what it is bonded to into one model unit, and the
// structure is still written under the job's own chains (colabfold-cpp d63f50f)
const outputChains = (batch) => batch.outputAsymId ?? batch.asymId;

/**
 * One LINK record per declared bond both of whose ends name an atom this batch wrote - `{asym, residue, atom}`, asym
 * 0-based over polymers then ligands, which is the batch's own `asymId - 1`. An end with no atom (a token-level
 * `A12 - B1`) has nothing to draw a stick between, and is left out.
 */
function linkRecords(records, links) {
  if (!Array.isArray(links)) return [];
  const linkCount = links.length;
  if (linkCount === 0) return [];
  // the record head's own columns: atom name 13-16, residue name 18-20, chain 22, residue number 23-26
  const byAtom = new Map();
  for (const record of records) {
    if (record === "TER") continue;
    const atom = record.head.slice(12, 16).trim();
    if (atom.length === 0) continue;
    const key = `${record.asym}:${record.resSeq}:${atom}`;
    if (!byAtom.has(key)) byAtom.set(key, record.head);
  }
  const lines = [];
  for (let i = 0; i < linkCount; i += 1) {
    const link = links[i];
    if (link == null || typeof link !== "object") continue;
    const { from, to } = link;
    if (!from || typeof from !== "object" || !to || typeof to !== "object") continue;
    const { asym: fromAsym, residue: fromResidue, atom: fromAtom } = from;
    const { asym: toAsym, residue: toResidue, atom: toAtom } = to;
    if (
      !Number.isSafeInteger(fromAsym) || !Number.isSafeInteger(fromResidue)
      || typeof fromAtom !== "string" || fromAtom.length === 0
      || !Number.isSafeInteger(toAsym) || !Number.isSafeInteger(toResidue)
      || typeof toAtom !== "string" || toAtom.length === 0
    ) continue;
    const a = byAtom.get(`${fromAsym}:${fromResidue}:${fromAtom}`);
    const b = byAtom.get(`${toAsym}:${toResidue}:${toAtom}`);
    if (a === undefined || b === undefined) continue;
    lines.push(linkLine(a, b));
  }
  return lines;
}

/**
 * The LINK record joining two atom records (or their heads), in the format's columns: name 13-16, residue name 18-20,
 * chain 22, residue number 23-26, and the second end from column 43.
 */
export function linkLine(a, b) {
  // (a fifth residue digit sits in the insertion code's column, 27 - colabfold-cpp 5237f1c)
  const end = (record) => record.slice(12, 16) + " " + record.slice(17, 20) + " " + record.slice(21, 27);
  return "LINK        " + end(a) + " ".repeat(15) + end(b);
}

/**
 * LINK records for declared bonds over a PDB's own atom records - each end `[chain, residue, atom]` as the records
 * spell it (the chain letter in column 22) - for a writer that has no batch: BioEmu2's (shared/bioemu2/structure.js,
 * tools/native-ref/bioemu2/export_input.mjs). An end the records do not have is left out.
 */
export function pdbLinkRecords(records, bonds) {
  if (bonds === undefined || bonds.length === 0) return [];
  const byAtom = new Map();
  for (const record of records) {
    if (!record.startsWith("ATOM") && !record.startsWith("HETATM")) continue;
    // (five columns, as colabfold-cpp pdb.h reads them: a five-digit residue number runs into the insertion-code column)
    const key = `${record[21]}:${parseInt(record.slice(22, 27), 10)}:${record.slice(12, 16).trim()}`;
    if (!byAtom.has(key)) byAtom.set(key, record);
  }
  const lines = [];
  for (const [from, to] of bonds) {
    const a = byAtom.get(`${from[0]}:${from[1]}:${from[2]}`);
    const b = byAtom.get(`${to[0]}:${to[1]}:${to[2]}`);
    if (a !== undefined && b !== undefined) lines.push(linkLine(a, b));
  }
  return lines;
}

/** The position-free part of `toPdb`'s output for a batch, built once. */
// `chainIds`: the job's chain ids in asym order (expandEntities' chainIds). A record holds one character of chain, so
// they name the chains only when every one is a single letter; otherwise, and with none, the positional letters
// (colabfold-cpp pdb.h pdbText, rule for rule). The cache is per batch AND per id list.
function pdbTemplate(batch, chainIds) {
  const describe = (v) => (v == null || typeof v === "number" || typeof v === "boolean" || typeof v === "string"
    ? String(v) : typeof v);
  const { tokens, dense, sequence } = batch;
  if (!Number.isSafeInteger(tokens) || tokens < 0) {
    throw new RangeError(`toPdb: batch.tokens must be a non-negative safe integer, got ${describe(tokens)}`);
  }
  if (!Number.isSafeInteger(dense) || dense < 0) {
    throw new RangeError(`toPdb: batch.dense must be a non-negative safe integer, got ${describe(dense)}`);
  }
  if (!Number.isSafeInteger(tokens * dense)) {
    throw new RangeError(`toPdb: batch.tokens * batch.dense must be a safe integer, got ${tokens} * ${dense}`);
  }
  const residueIndex = batch.features?.residueIndex;
  if (residueIndex == null) {
    throw new TypeError("toPdb: batch.features.residueIndex is required");
  }
  let key = "";
  if (Array.isArray(chainIds)) {
    const chainIdCount = chainIds.length;
    if (chainIdCount > 0) {
      let valid = true;
      for (let i = 0; i < chainIdCount; i += 1) {
        const id = chainIds[i];
        if (typeof id !== "string" || !/^[\x21-\x7e]$/.test(id)) { valid = false; break; }
        key += id;
      }
      if (!valid) key = "";
    }
  }
  const byIds = PDB_TEMPLATES.get(batch);
  const cached = byIds?.get(key);
  let cacheHit = cached !== undefined && cached.tokens === tokens && cached.dense === dense;
  let resSeqs = cacheHit ? null : new Int32Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    const resIdx = residueIndex[token];
    if (!Number.isSafeInteger(resIdx) || resIdx < -9999 || resIdx > 99999) {
      throw new RangeError(
        `toPdb: batch.features.residueIndex[${token}] must be an integer in [-9999, 99999], got ${describe(resIdx)}`);
    }
    if (cacheHit) {
      if (cached.resSeqs[token] !== resIdx) {
        cacheHit = false;
        resSeqs = new Int32Array(tokens);
        resSeqs.set(cached.resSeqs.subarray(0, token));
        resSeqs[token] = resIdx;
      }
    } else {
      resSeqs[token] = resIdx;
    }
  }
  if (cacheHit) return cached;
  const records = [];
  const conect = [];
  let serial = 1;
  // 🔴 ONE LETTER PER CHAIN, NOT "A" FOR EVERYTHING. A complex written as one
  // chain is a single 126-residue protein as far as any viewer or scoring tool
  // is concerned, with a peptide bond implied across an interface that has
  // none.
  // 🔴 SIXTY-TWO, NOT TWENTY-SIX: a PDB chain is one character, and the 27th chain of a large
  // complex wrapped back onto A and was MERGED with it in every reader. Upper case, then lower case,
  // then digits - the convention viewers accept - before the format runs out (an mmCIF names them
  // all; cuda/af3 writes one with --out=*.cif).
  const CHAIN_CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const chains = outputChains(batch);
  const hasChains = chains != null;
  const chainValid = hasChains ? new Uint8Array(tokens) : null;
  const tokenAsyms = new Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    const raw = hasChains ? chains[token] : 1;
    const valid = Number.isSafeInteger(raw) && raw >= 1;
    if (chainValid !== null) chainValid[token] = valid ? 1 : 0;
    tokenAsyms[token] = valid ? raw : 1;
  }
  const chainLetter = (token) => {
    const asym = tokenAsyms[token];
    if (asym <= key.length) return key[asym - 1];
    return CHAIN_CHARACTERS[(asym - 1) % CHAIN_CHARACTERS.length];
  };
  // 🔴 A LIGAND IS HETATM, AND IT HAS A NAME. `sequence` covers the polymers,
  // so a ligand token indexed into it is undefined and used to be written as a
  // UNK residue - which a viewer draws as an unknown amino acid and a scoring
  // tool reads as part of the chain. The span table says which tokens belong to
  // which component, and the component's own code is its residue name.
  //
  // 🔴 A MODIFIED RESIDUE IS THE SAME PROBLEM ONE STEP FURTHER IN. Its tokens
  // are inside the chain, so `sequence` HAS a letter at that position - but
  // `sequence` is indexed by RESIDUE and this loop walks TOKENS, and the two
  // stopped being the same number the moment a residue could be several
  // tokens. Every residue from the first modification onwards was named by
  // whatever letter happened to sit at its token index: a chain that reads as
  // a real protein and is not the one that was folded. residueOfToken is the
  // map, and a modified residue takes its component's own code, which is what
  // a PDB calls one.
  // (rf3's atomised STANDARD residue - one bonded to a ligand - is still an ATOM record of its own residue
  // name: colabfold-cpp 90cdf95)
  const claimed = new Set();
  const { modifiedSpans, ligandSpans } = batch;
  const rawHetSpans = [];
  for (const list of [modifiedSpans, ligandSpans]) {
    if (!Array.isArray(list)) continue;
    const count = list.length;
    for (let i = 0; i < count; i += 1) rawHetSpans.push(list[i]);
  }
  const residueOfToken = batch.residueOfToken;
  const hasResOfToken = residueOfToken != null;
  const resOfTokenValid = hasResOfToken ? new Uint8Array(tokens) : null;
  const tokenResidues = new Array(tokens);
  for (let token = 0; token < tokens; token += 1) {
    if (hasResOfToken) {
      const raw = residueOfToken[token];
      const valid = Number.isSafeInteger(raw);
      resOfTokenValid[token] = valid ? 1 : 0;
      tokenResidues[token] = valid ? raw : (raw == null ? token : -1);
    } else {
      tokenResidues[token] = token;
    }
  }
  const normalizeSpan = (span) => {
    if (!span || typeof span !== "object") return null;
    const { code, oneToken, standard, from, count, bonds } = span;
    if (
      typeof code !== "string"
      || code.slice(0, 3).trim().length === 0
      || !/^[\x20-\x7e]+$/.test(code)
      || (oneToken !== undefined && typeof oneToken !== "boolean")
      || (standard !== undefined && typeof standard !== "boolean")
      || !Number.isSafeInteger(from) || from < 0
      || !Number.isSafeInteger(count) || count <= 0
      || from + count > tokens
      || (oneToken === true && count !== 1)
    ) return null;
    if (chainValid !== null && !chainValid[from]) return null;
    if (resOfTokenValid !== null && !resOfTokenValid[from]) return null;
    for (let offset = 1; offset < count; offset += 1) {
      const token = from + offset;
      if (chainValid !== null && (!chainValid[token] || tokenAsyms[token] !== tokenAsyms[from])) return null;
      if (resSeqs[token] !== resSeqs[from]) return null;
      if (resOfTokenValid !== null && (!resOfTokenValid[token] || tokenResidues[token] !== tokenResidues[from])) return null;
    }
    return {
      code,
      oneToken: oneToken === true,
      standard: standard === true,
      from,
      count,
      bonds: Array.isArray(bonds) ? bonds : null,
    };
  };
  const validSpans = [];
  for (const span of rawHetSpans) {
    const norm = normalizeSpan(span);
    if (norm !== null) validSpans.push(norm);
  }
  for (const span of validSpans) {
    if (!span.standard) continue;
    for (let offset = 0; offset < span.count; offset += 1) claimed.add(span.from + offset);
  }
  const hetSpans = [];
  const componentOf = new Map();
  for (const span of validSpans) {
    if (span.standard) continue;
    let overlaps = false;
    for (let offset = 0; offset < span.count; offset += 1) {
      if (claimed.has(span.from + offset)) { overlaps = true; break; }
    }
    if (overlaps) continue;
    hetSpans.push(span);
    for (let offset = 0; offset < span.count; offset += 1) {
      claimed.add(span.from + offset);
      componentOf.set(span.from + offset, span.code);
    }
  }
  const residueOf = (token) => tokenResidues[token];
  // 🔴 A NUCLEOTIDE'S RESIDUE NAME IS NOT ITS AMINO ACID'S. THREE_LETTER maps
  // the one-letter code through the amino-acid table, where `A` is ALA and `G`
  // is GLY - so a DNA chain came out of here as a poly-alanine peptide that
  // every viewer draws as a protein ribbon and every scoring tool reads as one.
  // A PDB names DNA " DA" and RNA "  A", right-justified in the field, which is
  // what distinguishes the two: the D is the only thing in the format that
  // says which.
  const chainKinds = batch.chainKinds;
  const chainOfResidue = batch.chainOfResidue;
  const predMask = batch.predDenseAtomMask;
  const nameChars = batch.displayAtomNameChars ?? batch.refAtomNameChars;
  const refElement = batch.refElement;
  const nucleicName = (residue) => {
    const kind = chainKinds?.[chainOfResidue?.[residue]];
    if (kind !== "dna" && kind !== "rna") return undefined;
    const code = sequence?.[residue];
    if (code === undefined) return undefined;
    return kind === "dna" ? `D${code}` : code;
  };
  // ...and which serial each ligand or modified-residue atom slot was written
  // as, so CONECT can name them. A multi-token ligand atom sits in slot zero
  // (`token * dense`), while a one-token modified residue packs its heavy atoms
  // into slots `token * dense + 0 .. dense - 1`; standard polymer residues have
  // no entry here.
  const serialOfSlot = new Map();
  for (let token = 0; token < tokens; token += 1) {
    const ligandCode = componentOf.get(token);
    const res = residueOf(token);
    const resName = (ligandCode
      ?? (res >= 0 ? (nucleicName(res)?.padStart(3) ?? THREE_LETTER[sequence?.[res]]) : undefined)
      ?? "UNK").padEnd(3).slice(0, 3);
    const chain = chainLetter(token);
    const resSeq = resSeqs[token];
    const asym = tokenAsyms[token] - 1;
    const resField = String(resSeq).padStart(4).padEnd(8);
    for (let atom = 0; atom < dense; atom += 1) {
      const slot = token * dense + atom;
      if (!predMask[slot]) continue;
      if (ligandCode !== undefined) serialOfSlot.set(slot, serial);
      const name = atomName(nameChars, slot);
      records.push({ slot, asym, resSeq, head:
        (ligandCode === undefined ? "ATOM  " : "HETATM")
        + String(serial % 100000).padStart(5) + " "
        + (name.length < 4 ? ` ${name}`.padEnd(4) : name.slice(0, 4)) + " "
        // (a residue name is three columns: a longer code - a crosslinker's XL-DSSO, a userCCD's own - is cut to
        // them, or every column after it shifts and the record names the wrong chain)
        + resName
        + " " + chain
        // 🔴 residue_index IS ALREADY 1-BASED. Adding one here shifted the whole
        // chain by a residue, which against a helical protein reads as a 3.7 A
        // RMSD and a TM-score of 0.37 - a plausible "wrong fold" rather than an
        // obvious bug. The real number was 0.69 A.
        // (a fifth digit takes the insertion code's column, so the coordinates stay in theirs - colabfold-cpp 5237f1c)
        + resField,
      tail: "          " + elementSymbol(refElement[slot]).padStart(2) });
      serial += 1;
    }
    if (token + 1 < tokens && tokenAsyms[token + 1] !== tokenAsyms[token]) {
      records.push("TER");
    }
  }
  // 🔴 CONECT, OR THE LIGAND IS A BAG OF ATOMS. A viewer handed no bonds
  // derives them from the DISTANCE between atoms - py2Dmol says so out loud
  // ("No bonds - will use distance calculation") - and on a diffusion
  // trajectory it re-derives them from EVERY frame's coordinates, which are
  // deliberately noisy until the last few steps. The sticks then appear, cross
  // and vanish frame to frame: the picture looks broken while the prediction
  // may be fine. The bonds are already known - they came out of the CCD - so
  // there is nothing to compute here, only to write down.
  //
  // Ligand-internal only. A covalent link between a ligand and a polymer is
  // not featurised yet (see featurise.js), so claiming one here would be the
  // writer inventing chemistry the fold never saw.
  //
  // Four partners per line, continued on another CONECT for an atom with more:
  // the record has room for exactly four and a fifth silently overruns into
  // the next field.
  const partners = new Map();
  const partner = (a, b) => {
    if (!partners.has(a)) partners.set(a, new Set());
    if (!partners.has(b)) partners.set(b, new Set());
    partners.get(a).add(b);
    partners.get(b).add(a);
  };
  const addSpanBonds = (bonds, limit, baseSlot, stride) => {
    const bondCount = bonds.length;
    for (let i = 0; i < bondCount; i += 1) {
      const bond = bonds[i];
      if (!bond || typeof bond !== "object") continue;
      const { from, to } = bond;
      if (!Number.isSafeInteger(from) || !Number.isSafeInteger(to)
          || from < 0 || to < 0 || from >= limit || to >= limit) continue;
      const a = serialOfSlot.get(baseSlot + from * stride);
      const b = serialOfSlot.get(baseSlot + to * stride);
      if (a === undefined || b === undefined || a === b) continue;   // a masked atom or self-bond
      partner(a, b);
    }
  };
  for (const span of hetSpans) {
    if (span.bonds === null) continue;
    // 🔴 A ONE-TOKEN MODIFIED RESIDUE (boltz2's) has its bonds' ends in its own SLOTS, not in the tokens after it:
    // read as tokens, it lost its own bonds and could bond a ligand after it (colabfold-cpp c258bfb)
    if (span.oneToken) {
      addSpanBonds(span.bonds, dense, span.from * dense, 1);
    } else {
      addSpanBonds(span.bonds, span.count, span.from * dense, dense);
    }
  }
  for (const [atom, bondedSet] of [...partners].sort((x, y) => x[0] - y[0])) {
    const bonded = [...bondedSet].sort((a, b) => a - b);
    for (let start = 0; start < bonded.length; start += 4) {
      // (a serial is five digits: past 99,999 atoms it wraps - as every serial field here - so the
      // columns stay where readers look; mmCIF holds such a fold whole)
      let line = "CONECT" + String(atom % 100000).padStart(5);
      for (const other of bonded.slice(start, start + 4)) line += String(other % 100000).padStart(5);
      conect.push(line);
    }
  }
  const template = { records, conect, tokens, dense, resSeqs };
  if (byIds === undefined) PDB_TEMPLATES.set(batch, new Map([[key, template]]));
  else byIds.set(key, template);
  return template;
}

/**
 * Every atom `toPdb` writes for a batch: its dense slot and what the file calls it - atom name,
 * residue name, chain and residue number, read off the very records `toPdb` emits, so a reader
 * matching a previous fold's PDB against a new batch names atoms exactly as that PDB did.
 *
 * @param {object} batch
 * @returns {{slot: number, atomName: string, resName: string, chain: string, resSeq: number}[]}
 */
export function pdbSlots(batch) {
  return pdbTemplate(batch).records.filter((record) => record !== "TER").map(({ slot, head }) => ({
    slot,
    atomName: head.slice(12, 16).trim(),
    resName: head.slice(17, 20).trim(),
    chain: head[21],
    resSeq: Number.parseInt(head.slice(22, 27), 10),
  }));
}
