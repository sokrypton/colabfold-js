/**
 * RoseTTAFold3's formal charges at a declared bond: atomworks 3.0.4's link chemistry on CCD graphs - af3-any-model's
 * rf3_link_chemistry.py, line for line, and colabfold-cpp's rf3_link_chemistry.h twin for twin.
 *
 * atomworks 3.0.4 is what `pip install rc-foundry` (1.0.0, atomworks[ml]>=3.0.2,<3.1) installs. rf3 builds every
 * component from its CCD entry WITH hydrogens, adds the declared bonds, and runs io/utils/link_chemistry.py
 * resolve_link_chemistry, which turns the two reactants into a linked product; only the formal charges it leaves reach
 * the model (ref_charge), so that is what this returns. In atomworks' order:
 *   1. each unit of link order removes one CCD leaving group of the linked atom (_remove_ccd_leaving_atoms);
 *   2. a leaving group that took a double bond with it gives the order back to a terminal O/S/N of the same residue
 *      (_restore_leaving_bond_orders_or_raise: a bonded cacodylate's O2 reads 0);
 *   3. an over-valent atom is repaired - a terminal P/S=O becomes P/S-O(-) (an ATP PG on a Lys NZ: O1G -1), a linked
 *      terminal O/S/N passes its double bond to a sibling, a hydrogen is displaced, a C=O under attack becomes C-O(-)
 *      (_resolve_overvalent_atoms);
 *   4. a fixed table of charge transitions (apply_link_product_charges: an N-glycosylated Asn's ND2 stays 0);
 *   5. a charged amide nitrogen is neutralised (_normalize_linked_amides);
 *   6. a product with no radical-free valence is REFUSED, as atomworks refuses it (_validate_link_valence: a Lys NZ
 *      double-bonded to ATP's PG).
 * A metal coordination bond takes no part (the caller passes covalent links only) and a pair given twice is one bond.
 */
import { RDKIT_DEFAULT_VALENCE, RDKIT_VALENCE } from "./rdkit-valence.js";

/** link_chemistry._is_valid_rdkit_valence: RDKit takes [XHn+c] with no radical (rdkit-valence.js). */
export function rdkitValidValence(element, charge, valence) {
  if (valence < 0) return false;
  if (charge < -4 || charge > 4 || valence > 12) {
    throw new Error(`rosettafold3 (atomworks link chemistry): ${element} with charge ${charge} and bond-order sum ${valence}`
      + " is outside the RDKit valence table");
  }
  const row = Object.hasOwn(RDKIT_VALENCE, element) ? RDKIT_VALENCE[element] : null;
  return row !== null && ((row[charge + 4] >> valence) & 1) === 1;   // (no row: RDKit parses no such element)
}

const SINGLE = 0, DOUBLE = 1, AROMATIC = 2, OTHER = 3;
const typeOf = (order) => (order === 1 ? SINGLE : order === 2 ? DOUBLE : OTHER);
const isHydrogen = (e) => e === "H" || e === "H2" || e === "D" || e === "T";
// atomworks.constants.DEFAULT_VALENCE, matched against an upper-case element: its 'Cl' and 'Br' never match
const defaultValence = (e) => ({ H: 1, C: 4, N: 3, O: 2, F: 1, B: 3 })[e] ?? -1;
const keyOf = (a, b) => (a < b ? `${a},${b}` : `${b},${a}`);
const sameList = (x, y) => x.length === y.length && x.every((v, i) => v === y[i]);

class Graph {
  constructor(residues, links) {
    this.res = []; this.name = []; this.element = []; this.charge = []; this.finite = []; this.offset = [];
    this.residues = residues;
    residues.forEach((r, i) => {
      this.offset.push(this.name.length);
      r.names.forEach((n, k) => {
        this.res.push(i); this.name.push(n); this.element.push(r.elements[k]);
        this.charge.push(r.charges[k]); this.finite.push(r.finite);
      });
    });
    this.alive = this.name.map(() => true);
    this.bonds = new Map();     // key -> [order, type]
    this.order = [];            // [lo, hi] in insertion order (biotite's bond list)
    residues.forEach((r, i) => {
      for (const b of r.bonds) this.add(this.offset[i] + b.i, this.offset[i] + b.j, b.order, b.aromatic ? AROMATIC : typeOf(b.order));
    });
    this.inter = [];
    for (const l of links) {
      const ia = this.offset[l.ra] + l.a, ib = this.offset[l.rb] + l.b;
      if (this.bonds.has(keyOf(ia, ib))) continue;   // (biotite's BondList keeps one bond per atom pair)
      this.add(ia, ib, l.order, typeOf(l.order));
      this.inter.push([ia, ib, l.order]);
    }
  }
  add(a, b, order, type) {
    const k = keyOf(a, b);
    if (!this.bonds.has(k)) this.order.push([Math.min(a, b), Math.max(a, b)]);
    this.bonds.set(k, [order, type]);
  }
  removeBond(a, b) { this.bonds.delete(keyOf(a, b)); }
  setBond(a, b, order) { this.bonds.set(keyOf(a, b), [order, typeOf(order)]); }
  neighbours(a) {
    const out = [];
    for (const [lo, hi] of this.order) {
      const bond = this.bonds.get(`${lo},${hi}`);
      if (bond === undefined || (lo !== a && hi !== a) || !this.alive[lo] || !this.alive[hi]) continue;
      out.push({ atom: lo === a ? hi : lo, order: bond[0], type: bond[1] });
    }
    return out;
  }
  degree(a) { return this.neighbours(a).reduce((s, n) => s + n.order, 0); }
  hydrogens(a) { return this.neighbours(a).filter((n) => isHydrogen(this.element[n.atom])).map((n) => n.atom); }
  heavy(a) { return this.neighbours(a).filter((n) => !isHydrogen(this.element[n.atom])).map((n) => n.atom); }
  // link_chemistry._displace_hydrogens, explicit hydrogens: unresolved (NaN) ones first
  displaceHydrogens(a, count, removed) {
    const all = this.hydrogens(a);
    const hs = [...all.filter((h) => !this.finite[h]), ...all.filter((h) => this.finite[h])].slice(0, Math.max(count, 0));
    for (const h of hs) { this.removeBond(a, h); removed.add(h); }
    return hs.length;
  }
  overvalent(a, degree) {
    let expected = defaultValence(this.element[a]);
    if (expected < 0) return false;
    if (this.element[a] !== "C") expected += this.charge[a];
    return degree[a] > expected;
  }
  degrees() { return this.name.map((_, a) => (this.alive[a] ? this.degree(a) : 0)); }
  where(a) { return `${this.residues[this.res[a]].code}/${this.name[a]}`; }
  valenceOk(a) { return rdkitValidValence(this.element[a], this.charge[a], this.degree(a)); }
}

// link_chemistry._leaving_groups_from_topology: atom -> the groups that disconnect when it goes and whose heavy atoms
// are all leaving (an all-hydrogen group: all of it leaving), each sorted, ordered by their least atom
function leavingGroups(r) {
  const nbrs = r.names.map(() => []);
  for (const b of r.bonds) { nbrs[b.i].push(b.j); nbrs[b.j].push(b.i); }
  const out = new Map();
  for (let a = 0; a < r.names.length; a += 1) {
    let unvisited = [];
    for (const n of nbrs[a]) if (!unvisited.includes(n)) unvisited.push(n);
    const comps = [];
    while (unvisited.length > 0) {
      const start = unvisited.pop();
      const seen = new Set([a, start]);
      const queue = [start], comp = [];
      while (queue.length > 0) {
        const n = queue.shift();
        comp.push(n);
        for (const m of nbrs[n]) if (!seen.has(m)) { seen.add(m); queue.push(m); }
      }
      comps.push(comp);
      unvisited = unvisited.filter((u) => !comp.includes(u));
    }
    const groups = [];
    for (const comp of comps) {
      const heavy = comp.filter((x) => r.elements[x] !== "H");
      if ((heavy.length > 0 ? heavy : comp).every((x) => r.leaving[x])) groups.push([...comp].sort((x, y) => x - y));
    }
    if (groups.length > 0) out.set(a, groups.sort((x, y) => x[0] - y[0]));
  }
  return out;
}

// link_chemistry._remove_ccd_leaving_atoms (no input coordinates: nothing is preserved)
function removeLeaving(g, groupsOf) {
  const displaceable = new Map(), linkedSet = new Set();
  for (const [a, b, o] of g.inter) {
    linkedSet.add(a); linkedSet.add(b);
    displaceable.set(a, (displaceable.get(a) ?? 0) + o);
    displaceable.set(b, (displaceable.get(b) ?? 0) + o);
  }
  const linked = [...linkedSet].sort((x, y) => x - y);
  const linkedNames = new Map();
  for (const a of linked) {
    if (!linkedNames.has(g.res[a])) linkedNames.set(g.res[a], new Set());
    linkedNames.get(g.res[a]).add(g.name[a]);
  }
  const leaving = new Set();
  for (const a of linked) {
    const r = g.res[a];
    const groups = groupsOf[r].get(a - g.offset[r]);
    if (groups === undefined) continue;
    const removable = groups.filter((grp) => grp.every((k) => !linkedNames.get(r).has(g.residues[r].names[k])));
    const budget = Math.max(0, displaceable.get(a));
    for (const grp of removable.slice(0, budget)) for (const k of grp) leaving.add(g.offset[r] + k);
  }
  for (const x of leaving) g.alive[x] = false;
}

// link_chemistry.get_leaving_atom_bond_type -> its order: the first non-single CCD bond to a leaving atom
function leavingBondOrder(g, groupsOf, a) {
  const r = g.res[a], local = a - g.offset[r];
  const groups = groupsOf[r].get(local);
  if (groups === undefined) return 0;
  const members = new Set(groups.flat());
  for (const b of g.residues[r].bonds) {
    if (b.i !== local && b.j !== local) continue;
    const other = b.i === local ? b.j : b.i;
    if (members.has(other) && (b.order !== 1 || b.aromatic)) return b.order;
  }
  return 0;
}

// link_chemistry._restore_leaving_bond_orders_or_raise
function restoreBondOrders(g, groupsOf) {
  const gained = new Map();
  for (const [a, b, o] of g.inter) { gained.set(a, (gained.get(a) ?? 0) + o); gained.set(b, (gained.get(b) ?? 0) + o); }
  const degree = g.degrees();
  const removed = new Set();
  for (const a of [...gained.keys()].sort((x, y) => x - y)) {
    const got = gained.get(a), lost = leavingBondOrder(g, groupsOf, a);
    if (lost <= got) continue;
    const r = g.res[a], local = a - g.offset[r];
    const expected = g.residues[r].bonds.filter((b) => b.i === local || b.j === local).reduce((s, b) => s + b.order, 0);
    const rounds = Math.min(lost - got, expected - degree[a]);
    for (let round = 0; round < rounds; round += 1) {
      const cands = [];
      for (const nb of g.neighbours(a)) {
        const n = nb.atom;
        if (nb.type !== SINGLE || g.res[n] !== r || !["O", "S", "N"].includes(g.element[n])) continue;
        const hasH = g.hydrogens(n).length > 0;
        const charge = g.charge[n] === -1 ? 0 : g.charge[n];
        const valence = degree[n] + 1 - (hasH ? 1 : 0);
        if (sameList(g.heavy(n), [a]) && (hasH || g.charge[n] === -1) && rdkitValidValence(g.element[n], charge, valence)) {
          cands.push({ element: g.element[n], charge, valence, n, hasH });
        }
      }
      if (cands.length === 0) {
        throw new Error(`rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at ${g.where(a)}`);
      }
      if (cands.some((c) => c.element !== cands[0].element || c.charge !== cands[0].charge || c.valence !== cands[0].valence)) {
        throw new Error(`rosettafold3 (atomworks link chemistry): ambiguous bond-order rearrangement at ${g.where(a)}`);
      }
      const pick = cands.find((c) => !c.hasH) ?? cands[0];   // (min over has_h: the first without)
      if (pick.hasH) g.displaceHydrogens(pick.n, 1, removed);
      g.setBond(a, pick.n, 2);
      g.charge[pick.n] = pick.charge;
      degree[a] += 1;
      degree[pick.n] += 1 - (pick.hasH ? 1 : 0);
    }
    if (degree[a] < expected) {
      throw new Error(`rosettafold3 (atomworks link chemistry): unsupported bond-order rearrangement at ${g.where(a)}`
        + ": the job must state the product bond orders");
    }
  }
  for (const x of removed) g.alive[x] = false;
}

// link_chemistry._lower_multiple_bond (its second product needs atomworks' implicit-hydrogen counts, which a CCD
// component with explicit hydrogens does not carry: as there, it never applies)
function lowerMultipleBond(g, a, degree, requireOvervalentPartner, impacted) {
  for (const nb of g.neighbours(a)) {
    const n = nb.atom, over = g.overvalent(n, degree);
    if (nb.order <= 1 || (g.element[n] !== "C" && g.element[n] !== "N") || g.res[n] !== g.res[a]
        || (requireOvervalentPartner && !over)) continue;
    if (!over) continue;
    g.setBond(a, n, nb.order - 1);
    degree[a] -= 1; degree[n] -= 1;
    impacted.add(a); impacted.add(n);
    return true;
  }
  return false;
}

// link_chemistry._maybe_fix_overvalent_carbon: the atoms to remove
function fixOvervalentCarbon(g, a, degree, removed, impacted) {
  const nbrs = g.neighbours(a);
  if (g.displaceHydrogens(a, 1, removed)) { degree[a] -= 1; return []; }
  const own = nbrs.map((nb) => g.res[nb.atom] === g.res[a]);
  const carbonyl = nbrs.some((nb, k) => own[k] && g.element[nb.atom] === "O" && nb.type === DOUBLE);
  if (carbonyl && own.some((o) => !o)) {
    for (let k = 0; k < nbrs.length; k += 1) {
      if (!(own[k] && nbrs[k].type === SINGLE)) continue;
      const n = nbrs[k].atom;
      if (g.element[n] === "N" && !g.finite[n] && g.heavy(n).length === 1) return [n, ...g.hydrogens(n)];
    }
  }
  for (const nb of nbrs) {
    if (g.element[nb.atom] === "O" && nb.type === DOUBLE) {
      g.setBond(a, nb.atom, 1);
      g.charge[nb.atom] = -1;
      degree[a] -= 1; degree[nb.atom] -= 1;
      impacted.add(nb.atom);
      return [];
    }
  }
  lowerMultipleBond(g, a, degree, false, impacted);
  return [];
}

// link_chemistry._rebalance_terminal_heteroatoms (3.0.4: every impacted atom with a bad valence is looked at)
function rebalanceTerminal(g, impacted, degree, removed) {
  for (const a of [...impacted].sort((x, y) => x - y)) {
    const el = g.element[a];
    if (g.valenceOk(a) || !["P", "S", "O", "N"].includes(el)) continue;
    const nbrs = g.neighbours(a);
    if (el === "P" || el === "S") {
      let pick = -1;
      for (const nb of nbrs) {
        const o = nb.atom;
        if (nb.type !== DOUBLE || g.element[o] !== "O") continue;
        const covalent = g.neighbours(o);
        if (g.res[o] === g.res[a] && covalent.length === 1 && covalent[0].atom === a
            && rdkitValidValence(el, g.charge[a], degree[a] - 1) && (pick < 0 || o < pick)) pick = o;
      }
      if (pick >= 0) {
        g.setBond(a, pick, 1);
        g.charge[pick] = -1;
        degree[a] -= 1; degree[pick] -= 1;
        impacted.add(pick);
      }
      continue;
    }
    const cands = [];
    for (const nb of nbrs) {
      const c = nb.atom;
      if (nb.type !== DOUBLE || g.res[c] !== g.res[a]) continue;
      for (const sb of g.neighbours(c)) {
        const s = sb.atom;
        if (sb.type !== SINGLE || g.res[s] !== g.res[a] || g.element[s] !== el) continue;
        if (!sameList(g.heavy(s), [c])) continue;
        const nH = g.hydrogens(s).length, hasH = nH > 0;
        const charge = g.charge[s] === -1 ? 0 : g.charge[s];
        if (rdkitValidValence(el, charge, degree[s] + 1 - (hasH ? 1 : 0))) cands.push({ chargeS: g.charge[s], nH, c, s, hasH, charge });
      }
    }
    if (cands.length === 0 || cands.some((x) => x.chargeS !== cands[0].chargeS || x.nH !== cands[0].nH)) continue;
    const c = cands[0];
    if (c.hasH) g.displaceHydrogens(c.s, 1, removed);
    g.setBond(a, c.c, 1);
    g.setBond(c.c, c.s, 2);
    g.charge[c.s] = c.charge;
    degree[a] -= 1;
    degree[c.s] += 1 - (c.hasH ? 1 : 0);
    impacted.add(c.s);
  }
}

// link_chemistry._resolve_overvalent_atoms: the impacted atoms still present
function resolveOvervalent(g) {
  const interAtoms = [...new Set(g.inter.flatMap(([a, b]) => [a, b]))].sort((x, y) => x - y);
  const impacted = new Set(interAtoms);
  const carbons = interAtoms.filter((a) => g.element[a] === "C"), others = interAtoms.filter((a) => g.element[a] !== "C");
  let degree = g.degrees();
  const removed = new Set();
  for (const a of carbons) if (g.overvalent(a, degree)) lowerMultipleBond(g, a, degree, true, impacted);
  rebalanceTerminal(g, impacted, degree, removed);
  for (const a of [...carbons, ...others]) {
    if (removed.has(a)) continue;
    const el = g.element[a];
    if (el === "S" && degree[a] === 3 && g.displaceHydrogens(a, 1, removed)) { degree[a] -= 1; continue; }
    if (!g.overvalent(a, degree)) continue;
    let gone = [];
    if (el === "C") gone = fixOvervalentCarbon(g, a, degree, removed, impacted);
    else if (el === "N" || el === "O") g.displaceHydrogens(a, degree[a] - defaultValence(el) - g.charge[a], removed);
    for (const x of gone) {
      for (const nb of g.neighbours(x)) g.removeBond(x, nb.atom);
      removed.add(x);
    }
    degree = g.degrees();
  }
  for (const x of removed) g.alive[x] = false;
  return [...impacted].filter((a) => g.alive[a]).sort((x, y) => x - y);
}

// link_chemistry.apply_link_product_charges
const LINK_PRODUCT_CHARGES = new Map([
  ["B,0,4", -1], ["C,1,4", 0], ["N,0,4", 1], ["O,-1,2", 0], ["O,0,1", -1], ["P,0,4", 1], ["S,0,3", 1],
  ["SE,0,1", -1], ["SE,0,3", 1],
]);
function applyCharges(g, impacted) {
  const inter = new Set();
  for (const [a, b] of g.inter) if (g.alive[a] && g.alive[b]) { inter.add(a); inter.add(b); }
  for (const a of impacted) {
    const deg = g.degree(a);
    if (deg === 1 && inter.has(a) && g.residues[g.res[a]].names.length > 1
        && !g.neighbours(a).some((nb) => g.res[nb.atom] === g.res[a])) {
      throw new Error(`rosettafold3 (atomworks link chemistry): ${g.where(a)} has a declared bond but no bond within its residue`);
    }
    const key = `${g.element[a]},${g.charge[a]},${deg}`;
    if (LINK_PRODUCT_CHARGES.has(key)) g.charge[a] = LINK_PRODUCT_CHARGES.get(key);
    else if (key === "O,0,3" && !g.neighbours(a).some((nb) => g.element[nb.atom] === "O")) g.charge[a] = 1;
  }
}

// link_chemistry._normalize_linked_amides
function normaliseAmides(g, impacted) {
  const removed = new Set();
  for (const a of impacted) {
    if (g.element[a] !== "N" || g.charge[a] !== 1) continue;
    const amide = g.neighbours(a).some((c) => g.element[c.atom] === "C"
      && g.neighbours(c.atom).some((o) => g.element[o.atom] === "O" && o.type === DOUBLE));
    if (!amide) continue;
    if (!g.displaceHydrogens(a, 1, removed)) {
      throw new Error(`rosettafold3 (atomworks link chemistry): cannot neutralise the amide nitrogen ${g.where(a)}`);
    }
    g.charge[a] -= 1;
  }
  for (const x of removed) g.alive[x] = false;
}

// link_chemistry._validate_link_valence (explicit hydrogens: an under-valent atom implicit hydrogens could complete passes)
function validate(g, impacted) {
  for (const a of impacted) {
    if (!g.alive[a] || g.valenceOk(a)) continue;
    const deg = g.degree(a);
    let completes = false;
    for (let h = 1; h <= 4 && !completes; h += 1) completes = rdkitValidValence(g.element[a], g.charge[a], deg + h);
    if (completes) continue;
    throw new Error(`rosettafold3 refuses this bond, as atomworks does: unresolved link valence at ${g.where(a)}`
      + ` (element=${g.element[a]}, charge=${g.charge[a]}, bond-order sum=${deg})`);
  }
}

/**
 * link_chemistry.infer_link_order, for a declared bond whose order is '?' (atomworks' bonds.py: 'sing'..'quad' kept,
 * '?' and '.' inferred): the higher of the two partners' CCD leaving-bond types (single if neither has one), capped,
 * for a partner whose start is not single, by its capacity - max(its CCD valence, RDKit's default) minus its retained
 * heavy-atom bonds, raised to the order if RDKit takes the product's valence. Throws where atomworks raises.
 */
export function inferLinkOrder(a, aName, b, bName) {
  const partners = [[a, aName], [b, bName]].map(([res, name]) => {
    const i = res.names.indexOf(name);
    if (i < 0) throw new Error(`Cannot infer link order: missing CCD atom ${res.code}/${name}`);
    return [res, i];
  });
  let order = 1;
  for (const [res, i] of partners) {   // (get_leaving_atom_bond_type as biotite's BondType: AROMATIC_SINGLE.. are 5..)
    const groups = leavingGroups(res).get(i);
    const members = new Set(groups === undefined ? [] : groups.flat());
    for (const bond of res.bonds) {
      if (bond.i !== i && bond.j !== i) continue;
      if (members.has(bond.i === i ? bond.j : bond.i) && (bond.order !== 1 || bond.aromatic)) {
        order = Math.max(order, bond.aromatic ? bond.order + 4 : bond.order);
        break;
      }
    }
  }
  for (const [res, i] of partners) {
    if (order === 1) continue;
    const groups = leavingGroups(res).get(i);
    const leaving = new Set(groups === undefined ? [] : groups.flat());
    let total = 0, retained = 0;
    for (const bond of res.bonds) {
      if (bond.i !== i && bond.j !== i) continue;
      total += bond.order;
      const other = bond.i === i ? bond.j : bond.i;
      if (!isHydrogen(res.elements[other]) && !leaving.has(other)) retained += bond.order;
    }
    const element = res.elements[i];
    if (!Object.hasOwn(RDKIT_DEFAULT_VALENCE, element)) throw new Error(`Cannot infer link order: RDKit has no element ${element}`);
    let capacity = Math.max(total, RDKIT_DEFAULT_VALENCE[element]) - retained;
    if (capacity < order && rdkitValidValence(element, res.charges[i], retained + order)) capacity = order;
    order = Math.min(order, capacity);
  }
  if (order < 1) {
    throw new Error(`Cannot infer link order for ${a.code}/${aName} - ${b.code}/${bName}: retained heavy-atom bonds leave`
      + " no valence; provide explicit product connectivity");
  }
  return order;
}

/**
 * The formal charges after atomworks' link chemistry: [residue, atom name, charge] for every atom whose charge
 * changed, in atom order; throws where atomworks raises.
 * @param residues {code, names, elements (upper case), charges, leaving, bonds: {i, j, order, aromatic}[], finite}[]
 * @param links {ra, a, rb, b, order}[]: declared covalent bonds and the polymer links of the residues they touch
 */
export function linkProductCharges(residues, links) {
  const g = new Graph(residues, links);
  const groupsOf = residues.map(leavingGroups);
  const before = [...g.charge];
  removeLeaving(g, groupsOf);
  restoreBondOrders(g, groupsOf);
  const impacted = resolveOvervalent(g);
  applyCharges(g, impacted);
  normaliseAmides(g, impacted);
  validate(g, impacted);
  const out = [];
  for (let a = 0; a < g.name.length; a += 1) if (g.alive[a] && g.charge[a] !== before[a]) out.push([g.res[a], g.name[a], g.charge[a]]);
  return out;
}
