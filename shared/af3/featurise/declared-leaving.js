/**
 * The leaving groups protenix and OpenDDE drop at each DECLARED bond, before tokenising (af3-any-model b61bd1d,
 * structure_cleaning.declared_bond_leaving_atoms, as protenix's remove_leaving_atoms): at each atom a declared bond
 * forms on, the CCD's leaving-flagged heavy atoms bonded to it - each start atom's connected leaving group, in CCD
 * order, one group per bond declared at that atom. AlphaFold 3's own rule is narrower: a glycan's O1 (glycanO1Leaving).
 *
 * What it reaches here: a LIGAND's atoms (a glycan's O1 at each glycosidic C1), and the leaving atom a chain END
 * keeps - a protein's C-terminal OXT when the bond is at its C (a head-to-tail cyclic peptide), a nucleotide's 5' OP3
 * at its P. A modified residue mid-chain has lost its leaving atoms already (polymerResidue).
 *
 * cuda/cpp/featurise/featurise.h carries the twin (declaredBondLeaving); test:featurise holds the two to the same bytes.
 */

/** clamp an integer span [from, from + count) into [0, atomsLength], or null when invalid/empty */
function clampSpan(atomsLength, from, count) {
  if (!Number.isSafeInteger(from) || !Number.isSafeInteger(count) || count <= 0) return null;
  const end = from + count;
  if (!Number.isSafeInteger(end)) return null;
  const lo = Math.max(0, from), hi = Math.min(atomsLength, end);
  return lo < hi ? [lo, hi] : null;
}

function ligandParts(ligand, withGlycan = false) {
  if (!ligand || !Array.isArray(ligand.atoms)) return [];
  if (Array.isArray(ligand.residues)) return ligand.residues;
  return withGlycan
    ? [{ from: 0, count: ligand.atoms.length, glycan: ligand.glycan === true }]
    : [{ from: 0, count: ligand.atoms.length }];
}

/** the atoms (indices into component.atoms) of the first `count` leaving groups at `centre`, within one part */
export function leavingGroups(component, from, length, centre, count) {
  if (!component || !Array.isArray(component.atoms)) return [];
  if (typeof centre !== "string" || centre === "") return [];
  if (!Number.isSafeInteger(count) || count <= 0) return [];
  const span = clampSpan(component.atoms.length, from, length);
  if (span === null) return [];
  const [lo, hi] = span;
  let at = -1;
  for (let k = lo; k < hi; k += 1) if (component.atoms[k]?.name === centre) { at = k; break; }
  if (at < 0) return [];
  const neighbours = new Map();
  for (const bond of Array.isArray(component.bonds) ? component.bonds : []) {
    if (!bond || !Number.isSafeInteger(bond.from) || !Number.isSafeInteger(bond.to)) continue;
    if (bond.from === bond.to) continue;
    if (bond.from < lo || bond.from >= hi || bond.to < lo || bond.to >= hi) continue;
    if (!neighbours.has(bond.from)) neighbours.set(bond.from, []);
    if (!neighbours.has(bond.to)) neighbours.set(bond.to, []);
    neighbours.get(bond.from).push(bond.to);
    neighbours.get(bond.to).push(bond.from);
  }
  const leaving = (k) => component.atoms[k]?.leaving === true;
  const groups = [];
  for (const start of (neighbours.get(at) ?? []).filter(leaving).sort((a, b) => a - b)) {
    const group = new Set(), todo = [start];
    while (todo.length > 0) {
      const k = todo.pop();
      if (group.has(k)) continue;
      group.add(k);
      for (const m of neighbours.get(k) ?? []) if (leaving(m) && m !== at) todo.push(m);
    }
    const key = [...group].sort((a, b) => a - b).join(",");
    if (!groups.some((g) => g.key === key)) groups.push({ key, atoms: group });
  }
  return groups.slice(0, count).flatMap((g) => [...g.atoms]);
}

/** a ligand without the given atom indices: its bonds renumbered and its residues' spans recounted */
function withoutAtoms(ligand, drop) {
  if (!ligand || !Array.isArray(ligand.atoms) || drop.size === 0) return ligand;
  const renumber = new Map();
  const atoms = [];
  ligand.atoms.forEach((atom, k) => { if (!drop.has(k)) { renumber.set(k, atoms.length); atoms.push(atom); } });
  const bonds = (Array.isArray(ligand.bonds) ? ligand.bonds : [])
    .filter((b) => b && b.from !== b.to && renumber.has(b.from) && renumber.has(b.to))
    .map((b) => ({ ...b, from: renumber.get(b.from), to: renumber.get(b.to) }));
  const out = { ...ligand, atoms, bonds };
  if (Array.isArray(ligand.residues)) {
    out.residues = ligand.residues.map((part) => {
      if (!part || typeof part !== "object") return part;
      let kept = 0, first = -1;
      const span = clampSpan(ligand.atoms.length, part.from, part.count);
      if (span !== null) {
        const [lo, hi] = span;
        for (let k = lo; k < hi; k += 1) {
          if (!renumber.has(k)) continue;
          if (first < 0) first = renumber.get(k);
          kept += 1;
        }
      }
      return { ...part, from: first < 0 ? atoms.length : first, count: kept };
    });
  }
  return out;
}

function normaliseEndpoint(end, chainCount, ligands) {
  if (!end || typeof end.atom !== "string" || end.atom === "") return null;
  if (!Number.isSafeInteger(end.asym) || end.asym < 0) return null;
  if (!Number.isSafeInteger(end.residue) || end.residue < 1) return null;
  let residue = end.residue;
  if (end.asym >= chainCount) {
    const ligand = ligands[end.asym - chainCount];
    if (!ligand || !Array.isArray(ligand.atoms)) return null;
    if (ligandParts(ligand).length === 1) residue = 1;
  }
  return { asym: end.asym, residue, atom: end.atom };
}

function isSameEndpoint(a, b) {
  return a !== null && b !== null && a.asym === b.asym && a.residue === b.residue && a.atom === b.atom;
}

function ligandPartFor(ligand, residue) {
  if (!ligand || !Array.isArray(ligand.atoms)) return null;
  const parts = ligandParts(ligand);
  const part = parts.length === 1 ? parts[0] : parts[residue - 1];
  return part && typeof part === "object" ? part : null;
}

/** count valid declared-bond endpoints, normalising single-part ligand residue numbers to 1 before counting */
function countBondEndpoints(chainCount, ligands, bonds) {
  const counts = new Map();
  if (!Number.isSafeInteger(chainCount) || chainCount < 0) return counts;
  const ligandList = Array.isArray(ligands) ? ligands : [];
  const bondList = Array.isArray(bonds) ? bonds : [];
  for (const bond of bondList) {
    if (!bond) continue;
    const from = normaliseEndpoint(bond.from, chainCount, ligandList);
    const to = normaliseEndpoint(bond.to, chainCount, ligandList);
    if (isSameEndpoint(from, to)) continue;
    for (const end of [from, to]) {
      if (!end) continue;
      const key = `${end.asym}\u0000${end.residue}\u0000${end.atom}`;
      const prev = counts.get(key);
      if (prev) prev.n += 1;
      else counts.set(key, { asym: end.asym, residue: end.residue, atom: end.atom, n: 1 });
    }
  }
  return counts;
}

function partHasAtom(ligand, part, atomName) {
  if (!ligand || !Array.isArray(ligand.atoms) || !part || typeof atomName !== "string" || atomName === "") return false;
  const span = clampSpan(ligand.atoms.length, part.from, part.count);
  if (span === null) return false;
  const [lo, hi] = span;
  for (let k = lo; k < hi; k += 1) if (ligand.atoms[k]?.name === atomName) return true;
  return false;
}

/**
 * @param chains the polymer chains' sequences (featuriseProtein's, empty ones dropped)
 * @param chainKinds each chain's kind
 * @param modifications featuriseProtein's `modifications` ({chain, position, ...component})
 * @param ligands featuriseProtein's `ligands`
 * @param bonds the declared bonds ({from, to}: {asym, residue, atom})
 * @param allOfBondedLigand a ligand any bond names loses every leaving atom (esmfold2)
 * @returns {{ligands: object[], terminalDropped: Set<string>}} the ligands without their leaving groups, and the
 *   "chain:index" (index from 0) of each chain-end residue whose terminal atom goes
 */
export function declaredBondLeaving(chains, chainKinds, modifications, ligands, bonds, allOfBondedLigand = false) {
  const chainList = Array.isArray(chains) ? chains : [];
  const kindList = Array.isArray(chainKinds) ? chainKinds : [];
  const modList = Array.isArray(modifications) ? modifications : [];
  const ligandList = Array.isArray(ligands) ? ligands : [];
  const counts = countBondEndpoints(chainList.length, ligandList, bonds);
  const dropOf = ligandList.map(() => new Set());
  const terminalDropped = new Set();
  for (const { asym, residue, atom, n } of counts.values()) {
    if (asym >= chainList.length) {
      const k = asym - chainList.length;
      const ligand = ligandList[k];
      const part = ligandPartFor(ligand, residue);
      if (!part) continue;
      // (esmfold2, `bondedLigandLeavingAll`: esm's tokenize_ligand_ccd drops every CCD leaving atom of a ligand chain any
      // covalent bond names - CAC bonded at AS keeps AS C1 C2, both oxygens gone)
      if (allOfBondedLigand) {
        if (!partHasAtom(ligand, part, atom)) continue;
        ligand.atoms.forEach((one, idx) => { if (one?.leaving === true) dropOf[k].add(idx); });
        continue;
      }
      for (const idx of leavingGroups(ligand, part.from, part.count, atom, n)) dropOf[k].add(idx);
      continue;
    }
    const kind = kindList[asym] ?? "protein", length = chainList[asym]?.length;
    if (!Number.isSafeInteger(length) || length <= 0) continue;
    const at = residue - 1;
    const end = kind === "protein" ? at === length - 1 : at === 0;
    if (!end) continue;
    const terminalAtom = kind === "protein" ? "OXT" : "OP3";
    const modification = modList.find((m) => m?.chain === asym && m?.position === residue);
    let drops;
    if (modification !== undefined) {
      drops = Array.isArray(modification.atoms)
        && leavingGroups(modification, 0, modification.atoms.length, atom, n)
          .some((idx) => modification.atoms[idx]?.name === terminalAtom);
    } else {
      // (a standard residue's only heavy leaving atom: OXT on its C, OP3 on its P)
      drops = atom === (kind === "protein" ? "C" : "P");
    }
    if (drops) terminalDropped.add(`${asym}:${at}`);
  }
  return { ligands: ligandList.map((ligand, k) => withoutAtoms(ligand, dropOf[k])), terminalDropped };
}

/**
 * AlphaFold 3's own leaving-atom rule for a ligand (structure_cleaning.clean_structure, filter_leaving_atoms with
 * only_glycan_ligands_for_leaving_atoms, atom_layout.get_link_drop_atoms): every GLYCAN residue of a ligand chain
 * loses its O1 unless O1 is itself an end of a declared bond - standalone glycans included, the regime AF3 was trained
 * in (run_alphafold.py's --fix_standalone_glycans defaults off). Every family on AF3's pipeline applies it but the
 * three that keep a ligand whole (boltz2, intellifold2, chai1: `keepLigandLeavingAtoms`).
 *
 * 🔴 THIS FILE USED TO SAY "AlphaFold 3's RULE KEEPS EVERY ATOM OF A LIGAND", AND THAT WAS THE ORACLE'S CCD: the
 * reference featurised with a dictionary whose NAG carried no leaving flag, so its glycan kept O1 and so did this
 * port, exact against it. Given the full CCD AF3 drops all five O1s of the RNase B glycan, 190 tokens to 185.
 *
 * @param chainCount the polymer chains (a bond end's asym past them names a ligand)
 */
export function glycanO1Leaving(chainCount, ligands, bonds) {
  const ligandList = Array.isArray(ligands) ? ligands : [];
  if (!Number.isSafeInteger(chainCount) || chainCount < 0) return ligandList.slice();
  const bondList = Array.isArray(bonds) ? bonds : [];
  const bondedByAsym = new Map();
  for (const bond of bondList) {
    if (!bond) continue;
    const from = normaliseEndpoint(bond.from, chainCount, ligandList);
    const to = normaliseEndpoint(bond.to, chainCount, ligandList);
    if (isSameEndpoint(from, to)) continue;
    for (const end of [from, to]) {
      if (!end || end.atom !== "O1") continue;
      let residues = bondedByAsym.get(end.asym);
      if (residues === undefined) { residues = new Set(); bondedByAsym.set(end.asym, residues); }
      residues.add(end.residue);
    }
  }
  return ligandList.map((ligand, k) => {
    if (!ligand || !Array.isArray(ligand.atoms)) return ligand;
    const asym = chainCount + k;
    if (!Number.isSafeInteger(asym)) return ligand;
    const bondedResidues = bondedByAsym.get(asym);
    const parts = ligandParts(ligand, true);
    const drop = new Set();
    parts.forEach((part, p) => {
      if (!part || part.glycan !== true) return;
      // (one component answers to any valid residue number, as declaredBondLeaving reads it)
      const isBonded = bondedResidues !== undefined && (parts.length === 1 ? bondedResidues.size > 0 : bondedResidues.has(p + 1));
      if (isBonded) return;
      const span = clampSpan(ligand.atoms.length, part.from, part.count);
      if (span === null) return;
      const [lo, hi] = span;
      for (let a = lo; a < hi; a += 1) if (ligand.atoms[a]?.name === "O1") drop.add(a);
    });
    return withoutAtoms(ligand, drop);
  });
}

/**
 * chai-1's leaving groups at a declared bond on a LIGAND (`unresolvedLeavingAtoms`, af3-any-model's
 * _unresolved_leaving_atoms): stock chai keeps them as tokens with reference features - its atom_ref_mask - and does
 * not place them (atom_exists_mask false), so a NAG bonded to an Asn keeps O1 as a token the model never predicts.
 * The groups declaredBondLeaving would drop, as each ligand's atom indices.
 */
export function declaredLigandLeavingAtoms(chainCount, ligands, bonds) {
  const ligandList = Array.isArray(ligands) ? ligands : [];
  const out = ligandList.map(() => new Set());
  if (!Number.isSafeInteger(chainCount) || chainCount < 0) return out;
  const counts = countBondEndpoints(chainCount, ligandList, bonds);
  for (const { asym, residue, atom, n } of counts.values()) {
    const k = asym - chainCount;
    if (k < 0) continue;
    const ligand = ligandList[k];
    const part = ligandPartFor(ligand, residue);
    if (!part) continue;
    for (const a of leavingGroups(ligand, part.from, part.count, atom, n)) out[k].add(a);
  }
  return out;
}
