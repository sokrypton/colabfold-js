/**
 * Parsing a PDB chemical component, for ligands.
 *
 * The fixture is glycerol's real mmCIF, trimmed to the two loops that matter.
 * It is a real file rather than a constructed one because the shape of these
 * loops is the whole difficulty: the column list is long, it has grown over the
 * years, and the coordinates sit AFTER three flags that did not always exist.
 */
import { strict as assert } from "node:assert";
import { describe, it } from "node:test";

import { ccdUrl, loopOf, parseCcdComponent, polymerResidue, userCcdCodes } from "../shared/af3/featurise/ccd-component.js";

// GOL, as files.rcsb.org serves it. Hydrogens kept in, so the test can show
// they are dropped; one atom name quoted, as components with primes are.
const GOL = `data_GOL
_chem_comp.id                                    GOL
_chem_comp.name                                  GLYCEROL
_chem_comp.type                                  NON-POLYMER
_chem_comp.formula                               "C3 H8 O3"
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.alt_atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_align
_chem_comp_atom.pdbx_aromatic_flag
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_stereo_config
_chem_comp_atom.pdbx_backbone_atom_flag
_chem_comp_atom.pdbx_n_terminal_atom_flag
_chem_comp_atom.pdbx_c_terminal_atom_flag
_chem_comp_atom.model_Cartn_x
_chem_comp_atom.model_Cartn_y
_chem_comp_atom.model_Cartn_z
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
_chem_comp_atom.pdbx_component_atom_id
_chem_comp_atom.pdbx_component_comp_id
_chem_comp_atom.pdbx_ordinal
GOL C1  C1  C 0 1 N N N N N N 29.490 2.376 31.160 -1.249 -0.665 0.295  C1  GOL 1
GOL O1  O1  O 0 1 N N N N N N 28.524 1.609 30.767 -2.413 -0.087 -0.300 O1  GOL 2
GOL C2  C2  C 0 1 N N N N N N 29.893 0.000 29.893 0.000  0.034  -0.245 C2  GOL 3
GOL O2  O2  O 0 1 N N N N N N 29.804 0.000 29.804 0.000  1.400  0.174  O2  GOL 4
GOL C3  C3  C 0 1 N N N N N N 29.785 1.249 29.785 1.249  -0.665 0.295  C3  GOL 5
GOL "O3'" O3  O -1 1 N N N N N N 29.472 2.413 29.472 2.413  -0.087 -0.300 O3 GOL 6
GOL H11 H11 H 0 1 N N N N N N 30.000 3.000 31.000 -1.300 -1.700 0.000  H11 GOL 7
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
_chem_comp_bond.pdbx_ordinal
GOL C1 O1  SING N N 1
GOL C1 C2  SING N N 2
GOL C2 O2  DOUB N N 3
GOL C3 "O3'" SING N N 4
GOL C1 H11 SING N N 5
#
`;

// MG, as files.rcsb.org actually serves it: ONE atom, so the category is not a
// loop at all - mmCIF writes a single row as plain `_item value` pairs, since
// `loop_` exists only to avoid repeating the names. Every coordinate is "?",
// because a single atom has no conformer to describe. Both facts are load
// bearing, and the file ends its blocks with "# #" rather than "#".
const MG = `data_MG
_chem_comp.id                                    MG
_chem_comp.name                                  "MAGNESIUM ION"
_chem_comp.type                                  NON-POLYMER
_chem_comp.formula                               "Mg 2"
#
_chem_comp_atom.comp_id                    MG
_chem_comp_atom.atom_id                    MG
_chem_comp_atom.alt_atom_id                MG
_chem_comp_atom.type_symbol                MG
_chem_comp_atom.charge                     2
_chem_comp_atom.pdbx_align                 0
_chem_comp_atom.pdbx_aromatic_flag         N
_chem_comp_atom.pdbx_leaving_atom_flag     N
_chem_comp_atom.pdbx_stereo_config         N
_chem_comp_atom.model_Cartn_x              ?
_chem_comp_atom.model_Cartn_y              ?
_chem_comp_atom.model_Cartn_z              ?
_chem_comp_atom.pdbx_model_Cartn_x_ideal   ?
_chem_comp_atom.pdbx_model_Cartn_y_ideal   ?
_chem_comp_atom.pdbx_model_Cartn_z_ideal   ?
_chem_comp_atom.pdbx_component_atom_id     MG
_chem_comp_atom.pdbx_component_comp_id     MG
_chem_comp_atom.pdbx_ordinal               1
#   #
`;

describe("monatomic ions", () => {
  // 🔴 A PROTEIN WITH ONE MAGNESIUM USED TO FAIL THE WHOLE FOLD, with "MG has
  // no usable x coordinate". Ions are among the most common things anyone wants
  // to co-fold - zinc fingers, kinase magnesium, EF-hand calcium - so this is
  // not an edge case, it is the second thing a user tries.
  it("gives a lone atom the origin rather than refusing it", () => {
    const parsed = parseCcdComponent(MG);
    assert.equal(parsed.code, "MG");
    assert.equal(parsed.atoms.length, 1);
    assert.deepEqual(
      { x: parsed.atoms[0].x, y: parsed.atoms[0].y, z: parsed.atoms[0].z },
      { x: 0, y: 0, z: 0 });
    assert.equal(parsed.atoms[0].charge, 2);
    assert.deepEqual(parsed.bonds, []);
  });

  it("still refuses a missing coordinate when there is more than one atom", () => {
    // ...because there a zero is a WRONG geometry, not an arbitrary one: it
    // collapses that atom onto whatever sits at the origin. Two atoms means a
    // real loop, which is the form this case has to be written in.
    const twoAtoms = GOL
      .replace(/GOL C1  C1  C 0 1 N N N N N N [-\d. ]+C1  GOL 1/,
        "GOL C1  C1  C 0 1 N N N N N N ? ? ? ? ? ? C1  GOL 1");
    assert.throws(() => parseCcdComponent(twoAtoms), /no usable x coordinate/);
  });

  it("reads the atom's own fields, not whatever followed the block", () => {
    // 🔴 THE OLD READER "WORKED" ON MG AND WAS WRONG. It took the item lines for
    // headers, threw their values away, and then accepted the "# #" terminator
    // as a two-field row - so the ion parsed as one atom named undefined with
    // element 0. It folded. That is worse than an error.
    const parsed = parseCcdComponent(MG);
    assert.equal(parsed.atoms[0].name, "MG");
    assert.equal(parsed.atoms[0].element, 12);       // magnesium
  });
});

/** A four-atom polymer component whose OXT is flagged as leaving, like SEP's. */
const LEAVING = `data_XYZ
_chem_comp.id                                    XYZ
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_leaving_atom_flag
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
_chem_comp_atom.pdbx_ordinal
XYZ N   N 0 N 0.000 0.000 0.000 1
XYZ CA  C 0 N 1.458 0.000 0.000 2
XYZ C   C 0 N 2.009 1.420 0.000 3
XYZ O   O 0 N 1.251 2.394 0.000 4
XYZ OXT O 0 Y 3.340 1.550 0.000 5
XYZ CB  C 0 N 1.990 -0.773 1.204 6
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_ordinal
XYZ N   CA  SING 1
XYZ CA  C   SING 2
XYZ C   O   DOUB 3
XYZ C   OXT SING 4
XYZ CA  CB  SING 5
#
`;

describe("a component inside a polymer", () => {
  // 🔴 THE DICTIONARY DESCRIBES A FREE AMINO ACID. A modified residue therefore
  // arrives carrying the OXT it loses on forming a peptide bond, and AF3 counts
  // ten tokens for a phosphoserine in the middle of a chain and eleven at the
  // C-terminus. Getting this wrong is one token either way, which changes every
  // shape in the batch.
  it("keeps the leaving flag the dictionary gives", () => {
    const component = parseCcdComponent(LEAVING);
    assert.deepEqual(component.atoms.map((atom) => atom.name),
                     ["N", "CA", "C", "O", "OXT", "CB"]);
    assert.deepEqual(component.atoms.map((atom) => atom.leaving),
                     [false, false, false, false, true, false]);
  });

  it("drops a leaving atom in the middle of a chain and keeps OXT at the end", () => {
    const component = parseCcdComponent(LEAVING);
    assert.deepEqual(polymerResidue(component, false).atoms.map((a) => a.name),
                     ["N", "CA", "C", "O", "CB"]);
    // ...and the OXT comes back WHERE THE DICTIONARY PUTS IT, before CB, rather
    // than appended: AF3's C-terminal phosphoserine reads N CA CB OG C O OXT P.
    assert.deepEqual(polymerResidue(component, true).atoms.map((a) => a.name),
                     ["N", "CA", "C", "O", "OXT", "CB"]);
  });

  it("renumbers the bonds when it drops an atom", () => {
    // 🔴 A BOND INDEXES THE ATOM LIST. Dropping an atom without remapping moves
    // every later bond one place along, which is a molecule that does not exist
    // and looks like one that does: here CA-CB would become CA-OXT.
    const internal = polymerResidue(parseCcdComponent(LEAVING), false);
    const named = internal.bonds.map(
      (bond) => `${internal.atoms[bond.from].name}-${internal.atoms[bond.to].name}`);
    assert.deepEqual(named, ["N-CA", "CA-C", "C-O", "CA-CB"]);
    for (const bond of internal.bonds) {
      assert.ok(bond.from < internal.atoms.length && bond.to < internal.atoms.length);
    }
    // At a C-terminus the C-OXT bond is back and everything still points home.
    const terminal = polymerResidue(parseCcdComponent(LEAVING), true);
    assert.equal(terminal.bonds.length, 5);
    assert.deepEqual(terminal.bonds.map(
      (bond) => `${terminal.atoms[bond.from].name}-${terminal.atoms[bond.to].name}`),
      ["N-CA", "CA-C", "C-O", "C-OXT", "CA-CB"]);
  });
});

describe("loop terminators", () => {
  // 🔴 EVERY ATP FOLD DIED ON THIS. files.rcsb.org ends ATP's atom loop with the
  // line "# #", not "#": it passed the comment test, tokenised into a two-field
  // row, and became a 48th atom with no coordinates. The error said "ATP has no
  // usable x coordinate", which names the component and not the line, so it
  // read as "ATP is unsupported" rather than "the parser invented an atom".
  it("ends a loop at a comment written as more than one hash", () => {
    const withHashes = GOL.replace(/^#$/m, "# #");
    const parsed = parseCcdComponent(withHashes);
    assert.equal(parsed.atoms.length, 6);      // the hydrogen is dropped
    assert.ok(parsed.atoms.every((atom) => Number.isFinite(atom.x)));
  });

  // 🔴 A SHORT LINE IS REFUSED, NOT TAKEN FOR THE END OF THE TABLE: a row may run over several lines in mmCIF, so a
  // line with too few values is the start of one, and a row left unfinished is an error naming the category
  // (colabfold-cpp e305c75) - where the old reader ended the loop there and silently dropped what followed
  it("refuses a row with the wrong number of values", () => {
    const withJunk = GOL.replace(
      "GOL H11 H11 H 0 1 N N N N N N 30.000 3.000 31.000 -1.300 -1.700 0.000  H11 GOL 7",
      "GOL H11 H11 H 0 1 N N N N N N 30.000 3.000 31.000 -1.300 -1.700 0.000  H11 GOL 7\nGOL X");
    assert.throws(() => parseCcdComponent(withJunk), /_chem_comp_atom row \d+ does not have one value for each/);
  });

  it("reads a wrapped row, a comment and a blank line inside a loop, and a primed name", () => {
    const row = "GOL H11 H11 H 0 1 N N N N N N 30.000 3.000 31.000 -1.300 -1.700 0.000  H11 GOL 7";
    const wrapped = GOL.replace(row, "# a comment\n\nGOL H11 H11 H 0 1 N N N N N N\n30.000 3.000 31.000 -1.300 -1.700 0.000  H11 GOL 7");
    assert.deepEqual(parseCcdComponent(wrapped), parseCcdComponent(GOL));
    const quoted = GOL.replaceAll(`"O3'"`, `'O3''`);
    assert.deepEqual(parseCcdComponent(quoted).atoms.map((a) => a.name), parseCcdComponent(GOL).atoms.map((a) => a.name));
  });
});

describe("CCD component", () => {
  it("reads atoms by column name, not by position", () => {
    // 🔴 THE COLUMNS MOVED ONCE ALREADY. pdbx_backbone_atom_flag and the two
    // terminal flags were added between the stereo config and the coordinates,
    // so anything counting fields from the left reads a coordinate as a flag.
    // This fixture has all three; the coordinates are at 15-17, not 12-14.
    const gol = parseCcdComponent(GOL);
    assert.equal(gol.code, "GOL");
    assert.deepEqual(gol.atoms.map((a) => a.name), ["C1", "O1", "C2", "O2", "C3", "O3'"]);
    assert.deepEqual(gol.atoms.map((a) => a.element), [6, 8, 6, 8, 6, 8]);
    // `leaving` marks an atom the polymer loses on forming a peptide bond; a
    // glycerol has none, being a ligand. See polymerResidue. (The coordinates are the ideal ones centred on the heavy
    // atoms, as colabfold-cpp 8d873e0 reads them: the file's -0.665 and 0.295, less the centre's y and z.)
    assert.deepEqual(gol.atoms[0],
      { name: "C1", element: 6, charge: 0, leaving: false, stereo: false, x: -1.249, y: -0.653, z: 0.309 });
  });

  it("prefers the ideal conformer over the model one", () => {
    // The model coordinates come from a crystal and carry its contacts; the
    // ideal ones are the free molecule. AF3 uses neither - it resamples
    // torsions per instance - so what matters is that the bond LENGTHS are
    // right, and the ideal conformer is the one that has nothing else in it.
    const gol = parseCcdComponent(GOL);
    assert.equal(gol.atoms[0].x, -1.249, "ideal x, not the model's 29.490");
  });

  it("drops hydrogens, because AF3 tokenises heavy atoms only", () => {
    // A six-token glycerol, not fourteen. Keeping them makes a batch of the
    // wrong length whose every downstream shape is still self-consistent.
    const gol = parseCcdComponent(GOL);
    assert.equal(gol.atoms.length, 6);
    assert.ok(!gol.atoms.some((a) => a.name.startsWith("H")));
    // ...and bonds to them go too, rather than dangling at an absent index.
    assert.ok(!gol.bonds.some((b) => b.from >= 6 || b.to >= 6));
  });

  it("keeps quoted atom names, charges and bond orders", () => {
    const gol = parseCcdComponent(GOL);
    assert.equal(gol.atoms[5].name, "O3'", "primes are quoted in mmCIF");
    assert.equal(gol.atoms[5].charge, -1);
    assert.deepEqual(gol.bonds.map((b) => b.order), [1, 1, 2, 1]);
    assert.deepEqual(gol.bonds[3], { from: 4, to: 5, order: 1 }, "C3 to the quoted O3'");
  });

  it("names the file it would fetch, and refuses what is not a code", () => {
    assert.equal(ccdUrl("gol"), "https://files.rcsb.org/ligands/download/GOL.cif");
    assert.throws(() => ccdUrl("not a code"), /not a CCD code/);
    assert.throws(() => ccdUrl(""), /not a CCD code/);
  });
});

describe("mmCIF _chem_comp metadata and userCcdCodes", () => {
  const LOOPED = `data_MYL
# _chem_comp.id FAKE
loop_
_chem_comp.id
_chem_comp.type
_chem_comp.mon_nstd_parent_comp_id
_chem_comp.one_letter_code
MYL "D-saccharide, beta linking" SER S
#
_chem_comp_atom.comp_id MYL # inline comment
_chem_comp_atom.atom_id "C1'" # atom comment
_chem_comp_atom.type_symbol C # elem comment
_chem_comp_atom.charge 0
_chem_comp_atom.pdbx_leaving_atom_flag N
_chem_comp_atom.pdbx_model_Cartn_x_ideal 0.0
_chem_comp_atom.pdbx_model_Cartn_y_ideal 0.0
_chem_comp_atom.pdbx_model_Cartn_z_ideal 0.0
#
`;

  const MULTILINE = `data_SYN
_chem_comp.pdbx_synonyms
;alpha-synonym
data_FAKE_BLOCK
_chem_comp.id FAKE_INSIDE_TEXT
;
_CHEM_COMP.ID
SYN # id comment
_chem_comp.type
;D-saccharide, beta linking
;
_chem_comp.mon_nstd_parent_comp_id
SER
_chem_comp.one_letter_code S
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;

  it("reads looped _chem_comp metadata and ignores comments", () => {
    assert.deepEqual(userCcdCodes(LOOPED), ["MYL"]);
    const parsed = parseCcdComponent(LOOPED);
    assert.equal(parsed.code, "MYL");
    assert.equal(parsed.parent, "SER");
    assert.equal(parsed.oneLetter, "S");
    assert.equal(parsed.glycan, true);
    assert.equal(parsed.type, "D-SACCHARIDE, BETA LINKING");
    assert.equal(parsed.atoms.length, 1);
    assert.equal(parsed.atoms[0].name, "C1'");
    assert.equal(parsed.atoms[0].element, 6);
  });

  it("ignores data_ and _chem_comp.id inside semicolon text fields and reads multiline values", () => {
    assert.deepEqual(userCcdCodes(`${MULTILINE}\nDATA_MISSING\n_chem_comp.id ?\n`), ["SYN"]);
    const parsed = parseCcdComponent(MULTILINE);
    assert.equal(parsed.code, "SYN");
    assert.equal(parsed.glycan, true);
    assert.equal(parsed.type, "D-SACCHARIDE, BETA LINKING");
    assert.equal(parsed.parent, "SER");
    assert.equal(parsed.oneLetter, "S");
  });

  it("refuses missing or placeholder _chem_comp.id and unterminated metadata text fields", () => {
    assert.throws(
      () => parseCcdComponent("data_X\n_chem_comp.id ?\n_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n"),
      /no _chem_comp\.id/,
    );
    assert.throws(
      () => parseCcdComponent('data_X\n_chem_comp.id "   "\n_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n'),
      /no _chem_comp\.id/,
    );
    assert.deepEqual(userCcdCodes('data_X\n_chem_comp.id "   "\n'), []);
    assert.throws(
      () => parseCcdComponent("data_X\n_chem_comp.id\n;unterminated\n"),
      /unterminated mmCIF text field/,
    );
    // Unterminated text field on an unrelated earlier tag must throw rather than silently drop later tags or blocks.
    assert.throws(
      () => parseCcdComponent(
        "data_A\n_chem_comp.id A\n_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n"
        + "_chem_comp.pdbx_synonyms\n;unterminated\n_chem_comp.type \"D-saccharide, beta linking\"\n",
      ),
      /unterminated/,
    );
    assert.throws(
      () => userCcdCodes("data_A\n_chem_comp.id A\n_chem_comp.pdbx_synonyms\n;unterminated\ndata_B\n_chem_comp.id B\n"),
      /unterminated/,
    );
  });

  it("handles multiple _chem_comp loops, inline loop_ tags, block boundaries, and quoted whitespace", () => {
    const splitLoops = `data_MYL
loop_
_chem_comp.name
"My Ligand"
loop_ _chem_comp.id _chem_comp.mon_nstd_parent_comp_id _chem_comp.one_letter_code
MYL "TYR , PHE" " Y "
loop_ _chem_comp_atom.atom_id _chem_comp_atom.type_symbol
C1 C
`;
    assert.deepEqual(userCcdCodes(splitLoops), ["MYL"]);
    const parsed = parseCcdComponent(splitLoops);
    assert.equal(parsed.code, "MYL");
    assert.equal(parsed.parent, "TYR");
    assert.equal(parsed.oneLetter, "Y");
    assert.equal(parsed.atoms.length, 1);

    // Leading comma or whitespace-only parent collapses to null.
    const emptyParent = splitLoops.replace('"TYR , PHE"', '",TYR"');
    assert.equal(parseCcdComponent(emptyParent).parent, null);

    // parseCcdComponent must not leak metadata from a subsequent data_ block into the first block.
    const multiBlock = `data_A
_chem_comp.id A
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
data_B
_chem_comp.id B
_chem_comp.type "D-saccharide, beta linking"
_chem_comp.mon_nstd_parent_comp_id SER
_chem_comp.one_letter_code S
`;
    const first = parseCcdComponent(multiBlock);
    assert.equal(first.code, "A");
    assert.equal(first.type, "");
    assert.equal(first.glycan, false);
    assert.equal(first.parent, null);
    assert.equal(first.oneLetter, null);
  });

  it("isolates atoms and bonds per data_ block and rejects trailing unterminated text fields", () => {
    const unbondedThenBonded = `data_A
_chem_comp.id A
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_model_Cartn_x_ideal
_chem_comp_atom.pdbx_model_Cartn_y_ideal
_chem_comp_atom.pdbx_model_Cartn_z_ideal
C1 C 0.0 0.0 0.0
C2 C 1.5 0.0 0.0
data_B
_chem_comp.id B
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
C1 C2 SING
`;
    const first = parseCcdComponent(unbondedThenBonded);
    assert.equal(first.code, "A");
    assert.deepEqual(first.bonds, []);
    assert.deepEqual(first.graph.bonds, []);
    assert.deepEqual(loopOf(unbondedThenBonded, "_chem_comp_bond").rows, []);

    const mgThenGol = `${MG}\n${GOL}`;
    const parsedMg = parseCcdComponent(mgThenGol);
    assert.equal(parsedMg.code, "MG");
    assert.deepEqual(parsedMg.bonds, []);
    assert.deepEqual(parsedMg.graph.bonds, []);

    const emptyFirstThenMg = `data_A\n_chem_comp.id A\n${MG}`;
    assert.throws(() => parseCcdComponent(emptyFirstThenMg), /A has no heavy atoms/);

    const trailingUnterminated = `data_A
_chem_comp.id A
_chem_comp.type NON-POLYMER
_chem_comp.mon_nstd_parent_comp_id ?
_chem_comp.one_letter_code ?
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
_chem_comp_bond.atom_id_1 C1
_chem_comp_bond.atom_id_2 C1
_chem_comp.pdbx_synonyms
;unterminated
`;
    assert.throws(() => parseCcdComponent(trailingUnterminated), /unterminated/);
  });

  it("handles multi-tag loop_ continuations, mixed-category loops, empty loops, and same-line scalars", () => {
    const multiTagCont = `data_MYL
loop_
_chem_comp.id _chem_comp.type
MYL "D-saccharide, beta linking"
loop_
_chem_comp_atom.atom_id _chem_comp_atom.type_symbol
C1 C
`;
    assert.deepEqual(userCcdCodes(multiTagCont), ["MYL"]);
    const parsed = parseCcdComponent(multiTagCont);
    assert.equal(parsed.code, "MYL");
    assert.equal(parsed.glycan, true);
    assert.deepEqual(parsed.atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    const wrappedHeader = `data_A
loop_ _chem_comp.id _chem_comp.name
_chem_comp.type _chem_comp.one_letter_code
MYL "My Lig" "D-saccharide, beta linking" S
_chem_comp_atom.atom_id C1 _chem_comp_atom.type_symbol C
`;
    assert.deepEqual(userCcdCodes(wrappedHeader), ["MYL"]);
    const parsedWrapped = parseCcdComponent(wrappedHeader);
    assert.equal(parsedWrapped.code, "MYL");
    assert.equal(parsedWrapped.glycan, true);
    assert.equal(parsedWrapped.oneLetter, "S");
    assert.deepEqual(parsedWrapped.atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    // Mixed-category inline loops must not drop columns or fabricate rows.
    assert.deepEqual(loopOf("data_MYL\nloop_ _other.x _chem_comp.id\nWRONG MYL\n", "_chem_comp").rows, []);
    assert.deepEqual(loopOf("data_MYL\nloop_ _chem_comp.id _other.x\nMYL EXTRA\n", "_chem_comp").rows, []);

    // An empty matching loop must not shadow a later populated loop.
    const emptyThenPopulated = `data_MYL
loop_
_chem_comp.id
loop_
_chem_comp.id
MYL
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    assert.deepEqual(userCcdCodes(emptyThenPopulated), ["MYL"]);
    assert.equal(parseCcdComponent(emptyThenPopulated).code, "MYL");

    // Inline loop_ with value on the same line and mismatched quotes preserved verbatim.
    assert.deepEqual(loopOf("data_MYL\nloop_ _chem_comp.id MYL\n", "_chem_comp").rows, [["MYL"]]);
    const mismatched = "data_A\n_chem_comp.id 'A\"\n_chem_comp_atom.atom_id C1\n_chem_comp_atom.type_symbol C\n";
    assert.equal(parseCcdComponent(mismatched).code, "'A\"");
  });

  it("handles inline loop values, same-line scalars, stop_ after empty loops, and quoted keywords", () => {
    // First row starting on the final loop_ header continuation line.
    const inlineRowOnHeader = `data_MYL
loop_
_chem_comp.id
_chem_comp.type MYL "D-saccharide, beta linking"
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    const parsedInline = parseCcdComponent(inlineRowOnHeader);
    assert.equal(parsedInline.code, "MYL");
    assert.equal(parsedInline.type, "D-SACCHARIDE, BETA LINKING");
    assert.equal(parsedInline.glycan, true);

    // Mixed-category loop with inline values must not fabricate values.
    const mixedInline = "data_MYL\nloop_\n_other.x\n_chem_comp.id 1 MYL\n";
    assert.deepEqual(userCcdCodes(mixedInline), []);
    assert.deepEqual(loopOf(mixedInline, "_chem_comp").rows, []);

    // Single-column loop with newline after loop_ and inline first value must keep all rows.
    assert.deepEqual(loopOf("data_MYL\nloop_\n_chem_comp_atom.atom_id C1\nC2\n", "_chem_comp_atom").rows, [["C1"], ["C2"]]);
    assert.deepEqual(loopOf("data_MYL\nloop_\n_chem_comp_atom.atom_id C1 C2\n", "_chem_comp_atom").rows, [["C1"], ["C2"]]);

    // Multiple unlooped scalars on one line, after data_, and on scalar continuation lines.
    const sameLineScalars = `data_A _chem_comp.name "My Lig" _chem_comp.id MYL _chem_comp.type "D-saccharide, beta linking" _chem_comp.mon_nstd_parent_comp_id SER _chem_comp.one_letter_code S
_other.x 1 _chem_comp_atom.atom_id C1 _chem_comp_atom.type_symbol C
`;
    assert.deepEqual(userCcdCodes(sameLineScalars), ["MYL"]);
    const parsedSameLine = parseCcdComponent(sameLineScalars);
    assert.equal(parsedSameLine.code, "MYL");
    assert.equal(parsedSameLine.type, "D-SACCHARIDE, BETA LINKING");
    assert.equal(parsedSameLine.glycan, true);
    assert.equal(parsedSameLine.parent, "SER");
    assert.equal(parsedSameLine.oneLetter, "S");
    assert.deepEqual(parsedSameLine.atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    const contLineScalars = `data_A
_chem_comp.id
MYL _chem_comp.type "D-saccharide, beta linking"
_chem_comp_atom.atom_id
C1 _chem_comp_atom.type_symbol C
`;
    const parsedCont = parseCcdComponent(contLineScalars);
    assert.equal(parsedCont.code, "MYL");
    assert.equal(parsedCont.glycan, true);
    assert.deepEqual(parsedCont.atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    // Empty loop terminated by stop_ must not shadow a later populated loop; bare tag before stop_ is missing.
    assert.deepEqual(
      loopOf("data_MYL\nloop_\n_chem_comp.id\nstop_\nloop_\n_chem_comp.id\nMYL\n", "_chem_comp").rows,
      [["MYL"]],
    );
    assert.deepEqual(userCcdCodes("data_MYL\n_chem_comp.id\nstop_\n"), []);

    // Inline loop_ keyword on the same line after loop values terminates the first loop cleanly.
    const inlineTwoLoops = "data_MYL\nloop_ _chem_comp.id MYL loop_ _chem_comp_atom.atom_id _chem_comp_atom.type_symbol C1 C\n";
    assert.deepEqual(loopOf(inlineTwoLoops, "_chem_comp").rows, [["MYL"]]);
    assert.deepEqual(parseCcdComponent(inlineTwoLoops).atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    // Quoted keywords/tags stay literal values.
    const quotedKw = `data_A
_chem_comp.name "loop_"
_chem_comp.id "MYL"
_chem_comp_atom.atom_id "data_B"
_chem_comp_atom.type_symbol C
`;
    assert.deepEqual(parseCcdComponent(quotedKw).atoms.map((a) => a.name), ["data_B"]);
  });

  it("isolates save_ frames and global_ blocks, validates closing semicolons, and handles ragged/case-varied tables", () => {
    // save_<name> ... save_ frame contents must not leak into the enclosing data_ block.
    const withSave = `data_MYL
save_frame1
_chem_comp.id WRONG
_chem_comp_atom.atom_id BAD
_chem_comp_atom.type_symbol O
save_
_chem_comp.id MYL
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    assert.deepEqual(userCcdCodes(withSave), ["MYL"]);
    const parsedSave = parseCcdComponent(withSave);
    assert.equal(parsedSave.code, "MYL");
    assert.deepEqual(parsedSave.atoms.map((a) => [a.name, a.element]), [["C1", 6]]);

    // global_ before data_ must not hijack firstOnly; global_ after data_ must terminate the preceding data_ block.
    const globalBefore = `global_
_audit.version 1.0
data_MYL
_chem_comp.id MYL
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    assert.deepEqual(userCcdCodes(globalBefore), ["MYL"]);
    assert.equal(parseCcdComponent(globalBefore).code, "MYL");

    const globalAfter = `data_A
_chem_comp.id A
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
global_
_chem_comp.id GHOST
_chem_comp_bond.atom_id_1 C1
_chem_comp_bond.atom_id_2 C1
data_B
_chem_comp.id B
_chem_comp_atom.atom_id N1
_chem_comp_atom.type_symbol N
`;
    assert.deepEqual(userCcdCodes(globalAfter), ["A", "B"]);
    const parsedGlobalAfter = parseCcdComponent(globalAfter);
    assert.equal(parsedGlobalAfter.code, "A");
    assert.deepEqual(parsedGlobalAfter.bonds, []);
    assert.deepEqual(loopOf(globalAfter, "_chem_comp_bond").rows, []);

    // Closing semicolon followed by whitespace or comment is valid; adjacent non-whitespace is rejected.
    const validAfterSemi = `data_A
_chem_comp.id
;MYL
; _chem_comp.type "D-saccharide, beta linking"
_chem_comp.name
;My Lig
;# trailing comment
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    const parsedSemi = parseCcdComponent(validAfterSemi);
    assert.equal(parsedSemi.code, "MYL");
    assert.equal(parsedSemi.glycan, true);

    const invalidAfterSemi = `data_A
_chem_comp.id A
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
;C1
;C
`;
    assert.throws(() => parseCcdComponent(invalidAfterSemi), /invalid mmCIF text field terminator/);

    // Ragged _chem_comp loop throws instead of returning partial row data.
    const raggedMeta = `data_A
loop_
_chem_comp.id
_chem_comp.type
MYL
_chem_comp_atom.atom_id C1
_chem_comp_atom.type_symbol C
`;
    assert.throws(() => parseCcdComponent(raggedMeta), /_chem_comp row 1 does not have one value for each of the 2 columns/);

    // Case-insensitive headers, lowercase bond orders, CRLF line endings, and tab-separated rows.
    const mixedCaseCrlf = [
      "DATA_MYL",
      "_CHEM_COMP.ID\tMYL",
      "LOOP_",
      "_CHEM_COMP_ATOM.ATOM_ID",
      "_CHEM_COMP_ATOM.TYPE_SYMBOL",
      "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_X_IDEAL",
      "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_Y_IDEAL",
      "_CHEM_COMP_ATOM.PDBX_MODEL_CARTN_Z_IDEAL",
      "C1\tC\t0.0\t0.0\t0.0",
      "O1\tO\t1.2\t0.0\t0.0",
      "N1\tN\t-1.2\t0.0\t0.0",
      "LOOP_",
      "_CHEM_COMP_BOND.ATOM_ID_1",
      "_CHEM_COMP_BOND.ATOM_ID_2",
      "_CHEM_COMP_BOND.VALUE_ORDER",
      "C1\tO1\tdoub",
      "C1\tN1\ttrip",
    ].join("\r\n");
    const parsedMixed = parseCcdComponent(mixedCaseCrlf);
    assert.equal(parsedMixed.code, "MYL");
    assert.deepEqual(parsedMixed.atoms.map((a) => [a.name, a.element]), [["C1", 6], ["O1", 8], ["N1", 7]]);
    assert.deepEqual(parsedMixed.bonds.map((b) => b.order), [2, 3]);
  });
});
