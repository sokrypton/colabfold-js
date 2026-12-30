/**
 * A chemical component from the PDB's dictionary, for ligands.
 *
 *     const gol = parseCcdComponent(await (await fetch(ccdUrl("GOL"))).text());
 *
 * AF3's own featuriser reads a 515 MB CCD pickle. A browser cannot, and does not
 * need to: a fold touches the handful of components its ligands name, and each
 * is a small mmCIF file the PDB serves individually. The 21 polymer components
 * stay baked in reference-conformers.js, because every fold needs them.
 *
 * 🔴 THE COLUMN ORDER IS READ, NEVER ASSUMED. An mmCIF loop declares its columns
 * and the PDB has added some over the years - `pdbx_backbone_atom_flag` and the
 * two terminal flags are recent, and they sit in the MIDDLE of the atom loop,
 * between the stereo config and the coordinates. Code that counted fields from
 * the left read the coordinates as flags the day those appeared.
 *
 * 🔴 NOR ARE THE CHARGES, ON SOME COMPONENTS. AF3 reads `GetFormalCharge()`
 * off the RDKit molecule it built the conformer from, and only falls back to
 * this file's `charge` column when no conformer could be generated
 * (features.py:1626). RDKit reperceives: heme's dictionary entry puts -1 on two
 * carboxylate oxygens and two porphyrin nitrogens, and AF3 records 0 for all
 * four. Without RDKit in the page the dictionary's value is the honest choice -
 * it is the published chemistry - but it is not always AF3's, and the checker
 * reports the difference rather than hiding it. It reaches the model through
 * one linear into the atom conditioning, alongside the element and the name.
 *
 * 🔴 AND THE IDEAL COORDINATES ARE NOT AF3's. AF3 builds a fresh conformer per
 * instance with RDKit - fixed bond lengths and angles, random torsions - so its
 * reference positions for GOL bear no resemblance to the dictionary's, while
 * the atom names and elements match exactly. This is the same thing
 * the 21 amino acids already do (see reference-conformers.js), it costs about
 * 0.01 A of structure, and it is why the checker compares BONDED DISTANCES
 * rather than coordinates. Using the dictionary's ideal conformer is therefore
 * correct in the only sense available.
 */

/** Where the PDB serves one component. */
export function ccdUrl(code) {
  const upper = code.trim().toUpperCase();
  if (!/^[A-Z0-9]{1,5}$/.test(upper)) {
    throw new Error(`${code} is not a CCD code: expected 1-5 letters or digits`);
  }
  return `https://files.rcsb.org/ligands/download/${upper}.cif`;
}

const trimWs = (v) => v.replace(/^[ \t\n\v\f\r]+|[ \t\n\v\f\r]+$/g, "");
const isCifMissing = (v) => v === undefined || v === "" || v === "?" || v === ".";

// Scan one non-semicolon mmCIF line into typed tokens, stopping at an unquoted `#` comment.
// Quoted strings (`'...'` or `"..."` closing before whitespace or EOL) are always values, never keywords or tags.
function scanCifLineTokens(line, out) {
  let i = 0;
  while (i < line.length) {
    const c = line[i];
    if (/\s/.test(c)) { i += 1; continue; }
    if (c === "#") break;
    if (c === "'" || c === '"') {
      let close = line.indexOf(c, i + 1);
      while (close >= 0 && close < line.length - 1 && !/\s/.test(line[close + 1])) {
        close = line.indexOf(c, close + 1);
      }
      if (close >= 0) {
        out.push({ kind: "value", value: line.slice(i + 1, close) });
        i = close + 1;
        continue;
      }
    }
    let j = i;
    while (j < line.length && !/\s/.test(line[j])) j += 1;
    const raw = line.slice(i, j);
    const upper = raw.toUpperCase();
    if (upper.startsWith("DATA_") && upper.length > 5) out.push({ kind: "data", value: raw });
    else if (upper === "LOOP_") out.push({ kind: "loop", value: raw });
    else if (upper === "STOP_") out.push({ kind: "stop", value: raw });
    else if (upper === "GLOBAL_") out.push({ kind: "global", value: raw });
    else if (upper.startsWith("SAVE_") && upper.length > 5) out.push({ kind: "save_open", value: raw });
    else if (upper === "SAVE_") out.push({ kind: "save_close", value: raw });
    else if (upper === "DATA_") out.push({ kind: "keyword", value: raw });
    else if (raw[0] === "_") out.push({ kind: "tag", value: raw });
    else out.push({ kind: "value", value: raw });
    i = j;
  }
}

// Tokenize mmCIF text into per-block token streams, handling column-one `;...;` text fields and `#` comments.
function tokenizeCifBlocks(text, { firstOnly = false, requireDataHeader = false, label = "" } = {}) {
  const lines = text.split(/\r?\n/);
  const blocks = [];
  let current = null;
  let inGlobal = false;
  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const lineTokens = [];
    // 🔴 A `;` IN COLUMN ONE OPENS A TEXT FIELD THAT RUNS TO THE NEXT SUCH LINE - a value, never lines of their own
    if (line[0] === ";") {
      let block = line.slice(1);
      while (++i < lines.length && (lines[i] === "" || lines[i][0] !== ";")) {
        if (block !== "") block += "\n";
        block += lines[i];
      }
      if (i === lines.length) {
        throw new Error(label ? `${label} has an unterminated mmCIF text field` : "unterminated mmCIF text field");
      }
      lineTokens.push({ kind: "value", value: trimWs(block) });
      if (lines[i].length > 1) {
        const after = lines[i][1];
        if (!/\s/.test(after) && after !== "#") {
          throw new Error(label
            ? `${label} has an invalid mmCIF text field terminator`
            : "invalid mmCIF text field terminator");
        }
        scanCifLineTokens(lines[i].slice(1), lineTokens);
      }
    } else {
      scanCifLineTokens(line, lineTokens);
    }
    for (const tok of lineTokens) {
      if (tok.kind === "data") {
        inGlobal = false;
        if (current !== null) {
          blocks.push(current);
          if (firstOnly) return blocks;
        }
        current = [];
      } else if (tok.kind === "global") {
        if (current !== null) {
          blocks.push(current);
          if (firstOnly) return blocks;
          current = null;
        }
        inGlobal = true;
      } else {
        if (inGlobal) continue;
        if (current === null) {
          if (requireDataHeader) continue;
          current = [];
        }
        current.push(tok);
      }
    }
  }
  if (current !== null) blocks.push(current);
  return blocks;
}

// Parse one data block's token stream into ordered scalar and `loop_` items.
function parseCifBlock(tokens) {
  const items = [];
  let i = 0;
  while (i < tokens.length) {
    const tok = tokens[i];
    if (tok.kind === "save_open") {
      i += 1;
      while (i < tokens.length && tokens[i].kind !== "save_close") i += 1;
      if (i < tokens.length) i += 1;
    } else if (tok.kind === "loop") {
      i += 1;
      const tags = [];
      while (i < tokens.length && tokens[i].kind === "tag") {
        tags.push(tokens[i].value);
        i += 1;
      }
      const values = [];
      while (i < tokens.length && tokens[i].kind === "value") {
        values.push(tokens[i].value);
        i += 1;
      }
      if (tags.length > 0) items.push({ kind: "loop", tags, values });
      if (i < tokens.length && tokens[i].kind === "stop") i += 1;
    } else if (tok.kind === "tag") {
      const tag = tok.value;
      i += 1;
      if (i < tokens.length && tokens[i].kind === "value") {
        items.push({ kind: "scalar", tag, value: tokens[i].value });
        i += 1;
      } else {
        items.push({ kind: "scalar", tag, value: undefined });
      }
    } else {
      i += 1;
    }
  }
  return items;
}

function loopOfItems(items, prefix) {
  const prefixLower = `${prefix.toLowerCase()}.`;
  const scalarColumns = [];
  const scalarValues = new Map();
  let emptyLoopColumns = null;
  for (const item of items) {
    if (item.kind === "loop") {
      if (!item.tags.every((t) => t.toLowerCase().startsWith(prefixLower))) continue;
      if (item.values.length === 0) {
        if (emptyLoopColumns === null) emptyLoopColumns = item.tags.map((t) => t.slice(prefixLower.length));
        continue;
      }
      if (scalarValues.size > 0) break;
      const ncols = item.tags.length;
      if (item.values.length % ncols !== 0) {
        const badRow = Math.floor(item.values.length / ncols) + 1;
        throw new Error(`${prefix} row ${badRow} does not have one value for each of the ${ncols} columns`);
      }
      const columns = item.tags.map((t) => t.slice(prefixLower.length));
      const rows = [];
      for (let k = 0; k < item.values.length; k += ncols) rows.push(item.values.slice(k, k + ncols));
      return { columns, rows };
    }
    if (!item.tag.toLowerCase().startsWith(prefixLower)) continue;
    const col = item.tag.slice(prefixLower.length);
    const colLower = col.toLowerCase();
    if (!scalarColumns.some((c) => c.toLowerCase() === colLower)) scalarColumns.push(col);
    if (item.value !== undefined && !scalarValues.has(colLower)) scalarValues.set(colLower, item.value);
  }
  if (scalarValues.size > 0) {
    return { columns: scalarColumns, rows: [scalarColumns.map((c) => scalarValues.get(c.toLowerCase()) ?? "")] };
  }
  if (scalarColumns.length > 0) return { columns: scalarColumns, rows: [] };
  if (emptyLoopColumns !== null) return { columns: emptyLoopColumns, rows: [] };
  return { columns: [], rows: [] };
}

// Read one scalar mmCIF item outside `#` comments, `loop_` headers and `;...;` text fields, falling back
// to the first row of a single-category `<prefix>` `loop_` table (matching colabfold-cpp ccd.h cifValue).
function cifValueFromItems(items, key) {
  const keyLower = key.toLowerCase();
  for (const item of items) {
    if (item.kind === "scalar" && item.tag.toLowerCase() === keyLower && item.value !== undefined) {
      return item.value;
    }
  }
  const dot = key.indexOf(".");
  if (dot <= 0 || dot + 1 >= key.length) return undefined;
  const prefix = key.slice(0, dot);
  const prefixLower = keyLower.slice(0, dot + 1);
  for (const item of items) {
    if (item.kind !== "loop" || item.values.length === 0) continue;
    if (!item.tags.every((t) => t.toLowerCase().startsWith(prefixLower))) continue;
    const col = item.tags.findIndex((t) => t.toLowerCase() === keyLower);
    if (col < 0) continue;
    const ncols = item.tags.length;
    if (item.values.length % ncols !== 0) {
      const badRow = Math.floor(item.values.length / ncols) + 1;
      throw new Error(`${prefix} row ${badRow} does not have one value for each of the ${ncols} columns`);
    }
    return item.values[col];
  }
  return undefined;
}

/**
 * The column names of an mmCIF category and the rows under it.
 *
 * 🔴 A CATEGORY WITH ONE ROW IS NOT WRITTEN AS A LOOP, and that is how mmCIF
 * has always worked: `loop_` exists to avoid repeating item names, so a single
 * row is written as plain `_category.item value` pairs instead. Every monatomic
 * ion is such a category - MG, ZN, CL, K, FE2 - and reading only the looped
 * form found no atoms in any of them.
 *
 * It did not fail cleanly either. The item lines were taken for column headers,
 * their values discarded, and the "# #" line that follows was then accepted as
 * a two-field row - so MG parsed as one atom with no name, element zero and no
 * coordinates, and folded. A wrong answer, quietly.
 *
 * 🔴 A COMMENT OR A BLANK LINE DOES NOT END A LOOP, A ROW MAY RUN OVER
 * SEVERAL LINES, and a single-quoted 'C1'' is C1' - all valid mmCIF, and a userCCD written that way lost its remaining
 * atoms or bonds (colabfold-cpp e305c75, ccd.h loopOf). A row with the wrong number of values is refused rather than
 * ending the table. (files.rcsb.org ends ATP's atom loop with the line "# #": a comment.)
 */
export function loopOf(text, prefix) {
  const blocks = tokenizeCifBlocks(text, { firstOnly: true, label: prefix });
  if (blocks.length === 0) return { columns: [], rows: [] };
  return loopOfItems(parseCifBlock(blocks[0]), prefix);
}

/**
 * The components a job's `userCCD` defines (each `data_` block one, named by its
 * `_chem_comp.id`, as parseCcdComponent reads it), upper-cased - the codes AlphaFold 3
 * takes from it whatever their characters.
 *
 * @param {string} text
 * @returns {string[]}
 */
export function userCcdCodes(text) {
  return tokenizeCifBlocks(text, { requireDataHeader: true })
    .map((tokens) => {
      const code = cifValueFromItems(parseCifBlock(tokens), "_chem_comp.id");
      return code === undefined ? undefined : trimWs(code);
    })
    .filter((code) => !isCifMissing(code))
    .map((code) => code.toUpperCase());
}

// Python's int(float(text)) for a CCD charge, 0 where float() refuses it (strtod's grammar: a decimal or exponent number)
function ccdCharge(text) {
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(text)) return 0;
  const value = Number(text);
  return Number.isFinite(value) ? Math.trunc(value) : 0;
}

/**
 * Parse one component's mmCIF into the fields AF3's featuriser needs.
 *
 * 🔴 HYDROGENS ARE DROPPED. AF3 tokenises a ligand one token per HEAVY atom -
 * a six-token glycerol, not fourteen - and its reference arrays carry no
 * hydrogens at all. Keeping them produces a batch of the wrong length whose
 * every downstream shape is still self-consistent.
 *
 * @returns {{code: string, atoms: {name: string, element: number, charge: number,
 *            leaving: boolean, stereo: boolean, x: number, y: number, z: number}[],
 *           bonds: {from: number, to: number, order: number}[],
 *           parent: string | null, glycan: boolean, oneLetter: string | null,
 *           graph: object, type: string}}
 */
export function parseCcdComponent(text) {
  const blocks = tokenizeCifBlocks(text, { firstOnly: true });
  const items = blocks.length > 0 ? parseCifBlock(blocks[0]) : [];
  const rawCode = cifValueFromItems(items, "_chem_comp.id");
  const code = rawCode === undefined ? undefined : trimWs(rawCode);
  if (isCifMissing(code)) {
    throw new Error("this mmCIF has no _chem_comp.id");
  }

  const atomLoop = loopOfItems(items, "_chem_comp_atom");
  const atomColumns = atomLoop.columns.map((c) => c.toLowerCase());
  const at = (row, name) => {
    const index = atomColumns.indexOf(name.toLowerCase());
    return index < 0 ? undefined : row[index];
  };
  // The ideal conformer is the one with no crystal contacts in it. A component
  // occasionally lacks it, and then the model coordinates are what there is.
  //
  // 🔴 PER ATOM, NOT PER COLUMN, AND AN ION HAS NEITHER. The choice used to be
  // made once from whether the ideal COLUMNS existed, but a component can carry
  // the columns and leave them as "?" - which every monatomic ion does, because
  // a single atom has no conformer to describe. MG has the columns and no
  // values in them, so a protein with one magnesium failed the whole fold with
  // "MG has no usable x coordinate".
  //
  // 🔴 AND THE ORIGIN IS THE RIGHT ANSWER FOR EXACTLY ONE ATOM, not for a
  // missing coordinate in general. A conformer is only defined up to a rigid
  // motion and the diffusion head places the component itself, so for a lone
  // atom every point is equally correct and the origin is one of them. For a
  // component with several atoms a zero would be a WRONG geometry rather than
  // an arbitrary one - it would collapse that atom onto the others - so that
  // stays an error.
  const monatomic = atomLoop.rows.filter(
    (row) => !["H", "D"].includes((at(row, "type_symbol") ?? "").toUpperCase())).length === 1;
  // 🔴 AND ONE FRAME FOR THE WHOLE COMPONENT. AF3 takes the model coordinates for EVERY atom when any
  // ideal one is "?" (features.py's '?' in pos) - mixing ideal and model atoms puts two frames in
  // one conformer - and they are a CRYSTAL frame, TAC's 20-35 A from the origin, where AF3 itself
  // feeds an RDKit conformer about it and `ref_pos` is an atom feature as well as an offset. So
  // model coordinates are centred on their heavy atoms (AF3's tetracycline example: worst
  // ref_pos 46.8 A against its batch before).
  const heavy = atomLoop.rows.filter(
    (row) => !["H", "D"].includes((at(row, "type_symbol") ?? "").toUpperCase()));
  const ideal = heavy.every((row) => ["x", "y", "z"].every(
    (axis) => Number.isFinite(Number.parseFloat(at(row, `pdbx_model_Cartn_${axis}_ideal`)))));
  // 🔴 AND THE IDEAL COORDINATES ARE CENTRED TOO: about 250 entries (B12, everolimus, rifaximin's by 147 A) lie far
  // from the origin, and Boltz-2 and Chai-1, which embed the absolute position, distorted them (colabfold-cpp
  // 8d873e0; chai_lab all_atom_residue_tokenizer.py:558)
  const centre = { x: 0, y: 0, z: 0 };
  if (!monatomic) {
    for (const axis of ["x", "y", "z"]) {
      let sum = 0;
      for (const row of heavy) sum += Number.parseFloat(at(row, ideal ? `pdbx_model_Cartn_${axis}_ideal` : `model_Cartn_${axis}`));
      centre[axis] = sum / heavy.length;
    }
  }
  const coordinate = (row, axis) => {
    const column = ideal ? `pdbx_model_Cartn_${axis}_ideal` : `model_Cartn_${axis}`;
    const parsed = Number.parseFloat(at(row, column));
    if (monatomic) return 0;
    if (Number.isFinite(parsed)) return Math.round((parsed - centre[axis]) * 1000) / 1000;
    throw new Error(`${code} has no usable ${axis} coordinate`);
  };

  const byName = new Map();
  const atoms = [];
  for (const row of atomLoop.rows) {
    const symbol = (at(row, "type_symbol") ?? "").toUpperCase();
    if (symbol === "H" || symbol === "D") continue;
    const name = at(row, "atom_id") ?? "";
    byName.set(name, atoms.length);
    atoms.push({
      name,
      element: ELEMENT_SYMBOLS.indexOf(symbol) + 1,
      charge: Number.parseFloat(at(row, "charge") ?? "0") || 0,
      // 🔴 A LEAVING ATOM IS PRESENT IN THE COMPONENT AND ABSENT FROM THE
      // POLYMER. The dictionary describes a free amino acid, so a modified
      // residue carries the OXT it would lose on forming a peptide bond -
      // SEP has eleven heavy atoms here and AF3 gives it TEN tokens in the
      // middle of a chain and eleven at the C-terminus. The flag is kept
      // rather than acted on, because which end a residue sits at is not a
      // property of the component. See polymerResidue below.
      leaving: (at(row, "pdbx_leaving_atom_flag") ?? "N").toUpperCase() === "Y",
      // (a CCD stereocentre - RoseTTAFold3's chiral features read them: featurise.js chiralKeysOf)
      stereo: ["R", "S"].includes((at(row, "pdbx_stereo_config") ?? "N").toUpperCase()),
    });
    Object.assign(atoms[atoms.length - 1], {
      x: coordinate(row, "x"), y: coordinate(row, "y"), z: coordinate(row, "z"),
    });
  }
  if (atoms.length === 0) throw new Error(`${code} has no heavy atoms`);

  const bondLoop = loopOfItems(items, "_chem_comp_bond");
  const bondColumns = bondLoop.columns.map((c) => c.toLowerCase());
  const bondAt = (row, name) => {
    const index = bondColumns.indexOf(name.toLowerCase());
    return index < 0 ? undefined : row[index];
  };
  const bonds = [];
  for (const row of bondLoop.rows) {
    const from = byName.get(bondAt(row, "atom_id_1"));
    const to = byName.get(bondAt(row, "atom_id_2"));
    if (from === undefined || to === undefined) continue;   // a bond to a hydrogen
    // 🔴 AN AROMATIC FLAG WINS OVER THE VALUE ORDER, AS IN AF3's `_ccd_bond_orders` (code 4): a
    // guanine's imidazole is written SING/DOUB with pdbx_aromatic_flag Y, and the reference's bond
    // order for those five bonds is AROMATIC - what boltz2's bond-type plane reads.
    const aromatic = (bondAt(row, "pdbx_aromatic_flag") ?? "N").toUpperCase() === "Y";
    bonds.push({ from, to, order: aromatic ? 4 : (BOND_ORDERS[(bondAt(row, "value_order") ?? "SING").toUpperCase()] ?? 1) });
  }
  // 🔴 THE PARENT IS THE DICTIONARY'S, NOT THE SEQUENCE'S. AF3 replaces the residue with the
  // component and takes its restype from `mon_nstd_parent_comp_id`, so a modification on a
  // position whose letter is another residue still reads as its own parent - AlphaFold 3's own
  // modified_rna example puts 2'-O-methylguanosine on a C, and its tokens are G's.
  const named = cifValueFromItems(items, "_chem_comp.mon_nstd_parent_comp_id");
  const parentToken = named === undefined ? undefined : trimWs(named.split(",")[0]);
  const parent = isCifMissing(parentToken) ? null : parentToken.toUpperCase();
  // 🔴 A GLYCAN IS WHAT THE DICTIONARY'S TYPE SAYS IT IS: AF3's chemical_component_sets_gen.py calls a component a
  // glycan when `_chem_comp.type` has the word "saccharide" in it ("D-saccharide, beta linking"), and drops such a
  // ligand residue's O1 unless O1 is itself bonded (glycanO1Leaving). The value is usually QUOTED, with a comma in it.
  const rawTypeValue = cifValueFromItems(items, "_chem_comp.type");
  const rawType = rawTypeValue === undefined ? undefined : trimWs(rawTypeValue);
  const hasType = !isCifMissing(rawType);
  const glycan = hasType && /\bsaccharide\b/.test(rawType.toLowerCase());
  // (its one-letter code, which IntelliFold reads through the PROTEIN table whatever the chain: modifiedProteinLetter)
  const rawLetter = cifValueFromItems(items, "_chem_comp.one_letter_code");
  const letter = rawLetter === undefined ? undefined : trimWs(rawLetter);
  const oneLetter = isCifMissing(letter) ? null : letter.toUpperCase();
  // (the whole bond graph, HYDROGENS INCLUDED, for rf3's charge on an atom a declared bond forms on: atomworks counts
  // the bonds it still has, a hydrogen's among them - declaredBondCharge in featurise)
  const graph = {
    names: atomLoop.rows.map((row) => at(row, "atom_id") ?? ""),
    elements: atomLoop.rows.map((row) => at(row, "type_symbol") ?? ""),
    leaving: atomLoop.rows.map((row) => (at(row, "pdbx_leaving_atom_flag") ?? "N").toUpperCase() === "Y"),
    // (each atom's formal charge as atomworks' parse_ccd_cif reads it: Python's int(float(c)), and 0 where that
    // fails - rf3's link chemistry, link-chemistry.js)
    charges: atomLoop.rows.map((row) => ccdCharge(at(row, "charge") ?? "0")),
    bonds: bondLoop.rows.map((row) => [bondAt(row, "atom_id_1"), bondAt(row, "atom_id_2"),
                                       (bondAt(row, "value_order") ?? "SING").toUpperCase()]),
    aromatic: bondLoop.rows.map((row) => (bondAt(row, "pdbx_aromatic_flag") ?? "N").toUpperCase() === "Y"),
    // (every atom's coordinates, hydrogens included, for its stereocentres as colabfold-jax's _cif_centres finds them:
    // the ideal ones if every atom has them, else the model ones if every atom has those, else null - no centre at
    // all; featurise.js componentStereoCentres)
    conformer: conformerOf(atomLoop.rows, at),
  };
  // (its _chem_comp.type as colabfold-cpp ccd.h reads it - full unquoted value, upper-cased - for the Protenix
  // family's restype: ccdRestype in featurise.js)
  const ccdType = hasType ? rawType.toUpperCase() : "";
  return { code, atoms, bonds, parent, glycan, oneLetter, graph, type: ccdType };
}

/**
 * Several components as ONE ligand chain - a glycan written as AlphaFold 3's
 * `ccdCodes: ["NAG", "NAG", "BMA", "MAN", "MAN"]`. AF3 makes each component a
 * residue of one chain: its atoms are tokens numbered by component (residue
 * 1..5), each component its own reference conformer, every heavy atom kept but
 * a glycan's O1 (glycanO1Leaving, in featurise), its own bonds inside it,
 * and the links between components left to the job's bondedAtomPairs.
 *
 * @returns the parseCcdComponent shape, plus `residues: {code, from, count}[]`
 */
export function ligandChain(components) {
  if (components.length === 1) return components[0];
  const atoms = [];
  const bonds = [];
  const residues = [];
  for (const component of components) {
    const from = atoms.length;
    residues.push({ code: component.code, from, count: component.atoms.length, glycan: component.glycan === true,
                    graph: component.graph, type: component.type ?? "", oneLetter: component.oneLetter ?? null,
                    ...(component.fromUser === true ? { fromUser: true } : {}) });
    atoms.push(...component.atoms);
    for (const bond of component.bonds) bonds.push({ ...bond, from: bond.from + from, to: bond.to + from });
  }
  return { code: components.map((c) => c.code).join("-"), atoms, bonds, residues };
}

// A parent component's one-letter code in its chain's alphabet (SER -> S, DC -> C, G -> G), or null
const AMINO_LETTERS = { ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G",
  HIS: "H", ILE: "I", LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W",
  TYR: "Y", VAL: "V" };
export function parentLetter(parent, kind) {
  if (parent === null || parent === undefined) return null;
  if (kind === "protein") return AMINO_LETTERS[parent] ?? null;
  if (kind === "dna") return { DA: "A", DC: "C", DG: "G", DT: "T" }[parent] ?? null;
  return ["A", "C", "G", "U"].includes(parent) ? parent : null;
}

/**
 * A component as it appears INSIDE a polymer chain, with its leaving atoms
 * resolved and its bonds renumbered to match.
 *
 * 🔴 THE OXT COMES BACK ONLY AT A C-TERMINUS, which is what AF3 does: a
 * phosphoserine is ten tokens in the middle of a chain and eleven at the end,
 * the extra one an OXT sitting where the dictionary puts it - between O and the
 * modification's own atoms - rather than appended. Every other leaving atom
 * goes, since it is exactly the atom the peptide bond replaced.
 *
 * 🔴 AND THE BONDS ARE RENUMBERED, because they index the atom list. Dropping
 * an atom without remapping them silently rewires the residue: SEP's bonds
 * would move one place along from OXT onwards, which is a molecule that does
 * not exist and reads as a plausible one.
 *
 * @param {{code: string, atoms: object[], bonds: object[]}} component
 * @param {boolean} isCTerminal
 */
export function polymerResidue(component, isTerminal, terminalAtom = "OXT") {
  // the leaving atom a terminal residue keeps: a protein's OXT at its C-terminus, a nucleotide's OP3
  // at its 5' end (a modified base drops its OP3 mid-chain, as its parent nucleotide does)
  const keep = component.atoms.map(
    (atom) => !atom.leaving || (isTerminal && atom.name === terminalAtom));
  const renumbered = [];
  let next = 0;
  for (let index = 0; index < component.atoms.length; index += 1) {
    renumbered.push(keep[index] ? next++ : -1);
  }
  return {
    code: component.code,
    parent: component.parent ?? null,
    oneLetter: component.oneLetter ?? null,
    type: component.type ?? "",
    graph: component.graph,
    // 🔴 EACH KEPT ATOM REMEMBERS ITS INDEX IN THE COMPONENT, because a
    // one-token modified residue is laid out by that index and NOT compacted.
    // AF3 leaves the removed atom's dense slot EMPTY: a phosphoserine in the
    // middle of a chain reads N,CA,CB,OG,C,O,_,P,O1P,O2P,O3P with a hole at 6
    // where its OXT was. Compacting puts P in slot 6 and shifts every atom
    // after it, which is one wrong element and four wrong name characters
    // against the reference's batch - and, in the model, a phosphate whose
    // atoms are in the wrong places.
    atoms: component.atoms.filter((_, index) => keep[index])
      .map((atom, kept) => ({ ...atom,
        componentSlot: keep.reduce((at, k, index) =>
          (at >= 0 ? at : (k && renumbered[index] === kept ? index : -1)), -1) })),
    bonds: component.bonds
      .filter((bond) => renumbered[bond.from] >= 0 && renumbered[bond.to] >= 0)
      .map((bond) => ({ ...bond, from: renumbered[bond.from], to: renumbered[bond.to] })),
  };
}

// (the element list lives in shared/chem, which reads it too: af3 imports chem, never the other way)
export { ELEMENT_SYMBOLS } from "../../chem/elements.js";
import { ELEMENT_SYMBOLS } from "../../chem/elements.js";

// a coordinate as Python's float() reads it, else NaN ('?', '.', empty)
const pythonFloat = (text) => (text !== undefined && /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(text.trim())
  ? Number(text.trim()) : NaN);
// every atom's ideal coordinates, else its model ones, else null: colabfold-jax _cif_centres (rdkit_utils
// _parse_ideal_conformer, then _model_conformer_cif)
function conformerOf(rows, at) {
  for (const column of ["pdbx_model_Cartn_%_ideal", "model_Cartn_%"]) {
    const xyz = rows.map((row) => ["x", "y", "z"].map((axis) => pythonFloat(at(row, column.replace("%", axis)))));
    if (xyz.every((p) => p.every(Number.isFinite))) return xyz;
  }
  return null;
}

const BOND_ORDERS = { SING: 1, DOUB: 2, TRIP: 3, QUAD: 4, AROM: 1 };
