/**
 * A fold's numbers that cannot be right: the page refuses them whichever model made them.
 */
import { strict as assert } from "node:assert";
import { describe, it } from "node:test";

import { isImpossibleFold } from "../fold/input/impossible-fold.js";

const atom = (x, y, z, record = "ATOM  ") => `${record}    1  CA  ALA A   1    `
  + `${String(x).padStart(8)}${String(y).padStart(8)}${String(z).padStart(8)}  1.00 90.00           C`;
const pdb = (...lines) => ["HEADER    NAN IN A HEADER IS FINE", ...lines, "END"].join("\n");

describe("a fold that cannot be one", () => {
  it("passes a structure, at either end of what a file holds", () => {
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "-2.000", "3.000"), atom("9999.000", "-999.000", "0.000", "HETATM")) }), false);
  });

  it("refuses a coordinate that is not a number", () => {
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "NaN", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("Infinity", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-Infinity", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("+Infinity", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), atom("NaN", "NaN", "NaN", "HETATM")) }), true);
  });

  it("refuses blank, truncated, non-decimal, or column-overflow coordinate fields", () => {
    const truncatedAtHeader = "ATOM      1  CA  ALA A   1    ";
    const missingYZ = "ATOM      1  CA  ALA A   1       1.000";
    const missingZ = "ATOM      1  CA  ALA A   1       1.000   2.000";
    const partialZ = "ATOM      1  CA  ALA A   1       1.000   2.000   3.00";
    const partialZHet = "HETATM    1  C1  LIG A   1       1.000   2.000   3";
    assert.equal(isImpossibleFold({ pdb: pdb(truncatedAtHeader) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), truncatedAtHeader) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(missingYZ) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(missingZ) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(partialZ) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(partialZHet) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "        ", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "        ")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), atom("        ", "2.000", "3.000", "HETATM")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "0x10")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "0b11", "3.000", "HETATM")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0o77", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "-1000.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "-1000.000", "HETATM")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "10000.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", Math.fround(1.2345678e25).toFixed(3))) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "1.234e+25")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "-1.23e+25", "HETATM")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "1e0")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "1E-5", "3.000")) }), true);
    // Truncated or column-split scientific notation in x, y, or z must never pass as a normal fixed-point coordinate.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001.234e+2  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000-1.23e+2  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001.234e+2") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1.234e+2   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.23456e+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+0000001.23456e+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000-0000001.23456e+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.23456e+  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.234567e  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.23456D+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000001234.567  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.00000000001.2345678   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1.23456789.12345   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001.234567891.00 90.00           C") }), true);
    // Isolating spill cases: truncated z borrowing occupancy's leading space, multi-column integer spills, high-precision spills,
    // 9-char z spills into valid 100.00 occupancy, abutting dotless/right-padded/overwide fields, and Real(6.2) occupancy/tempFactor checks.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.00  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.234  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000000000099999.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+000000099999.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000-00001234.567  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+00001234.567  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0000000012345.678  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    -00001234.567   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000-00001234.567   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000000000001234.567   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    000000001234.567   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000-123.456789   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.0001234.5678901   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000-123.456789          1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   1.0009999.9999100.00100.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+0999.999100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000-0999.999100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00009999.999100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.5678100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000-123.4567100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.567e+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.56789D+25  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.5678  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.0001.23456789.12345  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    00000001.2345678   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.00000000001.23   90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM\t     1  CA  ALA A   1       1.000   2.000     NaN  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM 100000  CA  ALA A   1       1.000   2.000     NaN  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000  CA  ALA A   1         NaN   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("HETATM10000  O   HOH A   2         NaN   5.000   6.000  1.00 90.00           O") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+1000.000100.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+1000.0001.00   90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    +1000.0000002.0000003.0001.00   90.00           C") }), true);
    // Leftward overflow into reserved column 30 and z-spills disguised as a Real(6.2) occupancy followed by shifted columns.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1   -1234.567   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1   -1000.000   2.000   3.000") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000001.000  1.00 90.00") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000001.00100.009") }), true);
    // Short-line abutting spills and dotless 3/5/6-digit spills kill Real(6.2) quantifier and literal-dot mutants.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.0001.00") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000+1.00") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.0") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.567890") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.56789012") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.0001234.567890123") }), true);
    // Space-prefixed malformed occupancy / tempFactor fields (NaN, Inf, non-numeric, overwide) and non-space/tab separators.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000   NaN 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00   NaN           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00   NaN           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00abcdef           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00   Inf           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00123456           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00100.0            C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 100.00          C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\f1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00\v90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00100.00\vC") }), true);
    // Truncated non-blank occupancy/tempFactor fields on short lines (lengths 55-59, 61-65) and trailing vertical whitespace.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.00089") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.0") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 9") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.0") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 90.") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 100.") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\v") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  \v") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00\f") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000     \v 90.00           C") }), true);
    // Space-prefixed Real(6.2) boundary rejections (overflows, 3 decimals, double signs, bare punctuation, non-dot, vertical/trailing space).
    for (const badField of [
      "     .", "    -.", "    +.", "     -", "     +",
      "  1000", " 1000.", "  -100", " -100.", "  +100", " +100.",
      " --1.0", " ++1.0", " +-1.0", " --.50", " ++.50", " +-.50",
      " 1.234", "  .123", "  1a00", "  1e02", "   a50",
      " \v1.00", " \f9.00", " 1.00 ", " 90.0 ",
    ]) {
      assert.equal(isImpossibleFold({ pdb: pdb(`ATOM      1  CA  ALA A   1       1.000   2.000   3.000${badField} 90.00           C`) }), true, badField);
      assert.equal(isImpossibleFold({ pdb: pdb(`ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00${badField}           C`) }), true, badField);
    }
    // Exact 8-column range bounds, Real(8.3) precision limits, and non-space leading whitespace symmetrically across x, y, and z.
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-1000.00", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("+1000.00", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "-1000.00", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "+1000.00", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "-1000.00")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "+1000.00")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "-1000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "+1000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "10000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom(" 1.23456", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.234567", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("  1.2345", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom(".1234", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("\t1.000", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "\v2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "\f3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-0999.99", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("00000123", "2.000", "3.000")) }), true);
    // Truncated or 1-column-shifted right-justified coordinates leave trailing spaces in sliced columns.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1234.56 123.456 234.567  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    -123.45 -12.345 -12.345  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1   -123.456 123.456 123.456  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1   1234.567 123.456 123.456  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1.000   2.000   3.000     1.00 90.00           C") }), true);
    // Whitespace after ATOM (including vertical tab / form feed) is still an ATOM record.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM\v     1  CA  ALA A   1       1.000   2.000     NaN  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM\f     1  CA  ALA A   1       1.000   2.000     NaN  1.00 90.00           C") }), true);
    // Mutation-isolating Real(8.3) boundary checks across abutting fields (integer width, trailing space, fractional digits).
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.00000001234   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.00012.34      3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.00000001.23   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.0001.234567   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    000001234567.890   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    00001.234567.890   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1.2345674567.890   3.000  1.00 90.00           C") }), true);
    // Non-standard left-justified, leading-dot, or vertical-tab occupancy abutting z cannot be distinguished from a spilled z.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.0001.00   90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000.50    90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000+1.00  90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\v1.00  90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\f 1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00\f 9.00           C") }), true);
    for (const badToken of ["     .", "     +", "     -", "   +.", "   -.", " ++1.0", " --1.0", " +-1.0"]) {
      assert.equal(isImpossibleFold({ pdb: pdb(atom(badToken.trim(), "2.000", "3.000")) }), true, badToken);
      assert.equal(isImpossibleFold({ pdb: pdb(`ATOM      1  CA  ALA A   1       1.000   2.000   3.000${badToken.padStart(6)} 90.00           C`) }), true, badToken);
    }
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.00\t") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.00\t  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", (1.234e25).toFixed(3), "")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", (1.0000000000000002e25).toFixed(3), "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom((1.00000000001e30).toFixed(3), "", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "1.2345670e+25", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    1.2345670e+25   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM ") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM  ") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("HETATM") }), true);
    // Valid 6-column right-justified Real(6.2) occupancies/tempFactors, signed/integer/fewer-decimal/leading-dot coords, and tabs at col 55.
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000001.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000000.50 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000+10.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000-10.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("HETATM    1  O   HOH A   1       1.000   2.000   3.000100.00 20.00           O") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\t 1.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00\t90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00100.00\tC") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00-10.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000100.00+10.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 100.0           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000                       C") }), false);
    // Valid space/tab-prefixed Real(6.2) forms and blank trailing whitespace on short lines.
    for (const okField of [
      " -1.00", " +1.00", " -10.0", " +10.0", " -99.9", " +99.9",
      "   -10", "   +10", "  -10.", "  +10.",
      "  100.", "   100", "     1", "   .50", "  -.50", "  +.50", "    .5", "\t\t\t\t\t\t", " \t    ",
    ]) {
      assert.equal(isImpossibleFold({ pdb: pdb(`ATOM      1  CA  ALA A   1       1.000   2.000   3.000${okField} 90.00           C`) }), false, okField);
      assert.equal(isImpossibleFold({ pdb: pdb(`ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00${okField}           C`) }), false, okField);
    }
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000   ") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000\t\t") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000 \t") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00   ") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00\t") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 \t") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1", "2", "3")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000+999.999100.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    9999.9999999.999-999.999100.00100.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1    9999.9999999.999-999.999100.00100.00") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("9999.999", "-999.999", "+999.999")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("9999.", "-999.", "+999.")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("9999", "-999", "+999")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-.123", "+.123", ".500")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom(".5", "-.5", "+.5")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("100", "2.5", ".500")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1234.", "-.500", "+.500")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1         123  1234.5     123100.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM 100000  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM  10000  CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("HETATM10000  O   HOH A   2       4.000   5.000   6.000  1.00 90.00           O") }), false);
  });

  it("ignores non-ATOM records whose prefix starts with ATOM and handles CRLF and CR at column 54", () => {
    const nonAtom = "ATOMS     1  CA  ALA A   1       NaN     2.000   3.000";
    const numberedAtom = "ATOM2     1  CA  ALA A   1       NaN     2.000   3.000";
    const numberedCustom = "ATOM2  CUSTOM RECORD";
    const sixDigitSpace = "ATOM123456   CA  ALA A   1       NaN     2.000   3.000";
    const sixDigitNoSpace = "ATOM123456A  CA  ALA A   1       NaN     2.000   3.000";
    const eightDigit = "ATOM12345678 CA  ALA A   1       NaN     2.000   3.000";
    const nonHet = "HETAT     1  O   HOH A   1       NaN     2.000   3.000";
    const lowerAtom = "atom      1  CA  ALA A   1       NaN     2.000   3.000";
    const dashedAtom = "ATOM-     1  CA  ALA A   1       NaN     2.000   3.000";
    const midLineAtom = "REMARK    ATOM 1 HAS NaN";
    const midLineHet = "REMARK    HETATM 1 HAS NaN";
    const minimalA = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000";
    const minimalB = "HETATM    2  O   HOH A   2       4.000   5.000   6.000";
    const crlf = [minimalA, nonAtom, numberedAtom, numberedCustom, sixDigitSpace, sixDigitNoSpace, eightDigit, nonHet, lowerAtom, dashedAtom, midLineAtom, midLineHet, minimalB, "END"].join("\r\n");
    assert.equal(isImpossibleFold({ pdb: crlf }), false);
    assert.equal(isImpossibleFold({ pdb: 123 }), false);
    const cr = [minimalA, nonAtom, numberedAtom, numberedCustom, lowerAtom, dashedAtom, midLineAtom, midLineHet, minimalB, "END"].join("\r");
    assert.equal(isImpossibleFold({ pdb: cr }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000  CA  ALA A   1         NaN   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000\t CA  ALA A   1       1.000   2.000   3.000  1.00 90.00           C") }), false);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM1000000\t CA  ALA A   1         NaN   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("HETATMA0000  O   HOH A   2         NaN   5.000   6.000  1.00 90.00           O") }), true);
    const crIdentical = [minimalA, minimalA, "END"].join("\r");
    assert.equal(isImpossibleFold({ pdb: crIdentical }), true);
    const truncatedCrlf = [minimalA, "ATOM      2  CA  ALA A   2       4.000   5.000   6.00", "END"].join("\r\n");
    assert.equal(isImpossibleFold({ pdb: truncatedCrlf }), true);
    const truncatedCr = [minimalA, "ATOM      2  CA  ALA A   2       4.000   5.000   6.00", "END"].join("\r");
    assert.equal(isImpossibleFold({ pdb: truncatedCr }), true);
    const truncatedAfterNonAtomCr = [nonAtom, "ATOM      2  CA  ALA A   2       4.000   5.000   6.00", "END"].join("\r");
    assert.equal(isImpossibleFold({ pdb: truncatedAfterNonAtomCr }), true);
  });

  it("refuses a coordinate past the columns it has", () => {
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1e+30", "2.000", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "12345.678", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "  1.2345", "3.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1   \t   1.000   2.000   3.000  1.00 90.00           C") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.00010.00") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000001.000") }), true);
    assert.equal(isImpossibleFold({ pdb: pdb("ATOM      1  CA  ALA A   1       1.000   2.000   3.000001.001.00             C") }), true);
  });

  it("refuses every atom on one point, and passes empty, header-only, or one-atom structures", () => {
    assert.equal(isImpossibleFold({ pdb: "" }), false);
    assert.equal(isImpossibleFold({ pdb: pdb() }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "0.000"), atom("0.000", "0.000", "0.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-0.000", "0.000", "-0.000"), atom("0.000", "-0.000", "0.000")) }), true);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-1.000", "-2.000", "-3.000"), atom("1.000", "2.000", "3.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("-1.000", "-2.000", "-3.000"), atom("-2.000", "-2.000", "-3.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "0.000"), atom("1.000", "0.000", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "0.000", "0.000"), atom("0.000", "0.000", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "0.000"), atom("0.000", "0.001", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "1.000", "0.000"), atom("0.000", "0.000", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "0.000"), atom("0.000", "0.000", "1.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("0.000", "0.000", "1.000"), atom("0.000", "0.000", "0.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), atom("1.000", "2.000", "3.000"), atom("2.000", "2.000", "3.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), atom("2.000", "2.000", "3.000"), atom("1.000", "2.000", "3.000")) }), false);
    assert.equal(isImpossibleFold({ pdb: pdb(atom("1.000", "2.000", "3.000"), atom("2.000", "2.000", "3.000"), atom("NaN", "2.000", "3.000")) }), true);
  });

  it("refuses a confidence that is not a number", () => {
    const good = pdb(atom("1.000", "2.000", "3.000"));
    assert.equal(isImpossibleFold({ pdb: good, confidence: { meanPlddt: Number.NaN } }), true);
    assert.equal(isImpossibleFold({ pdb: good, confidence: { meanPlddt: Number.POSITIVE_INFINITY } }), true);
    assert.equal(isImpossibleFold({ pdb: good, confidence: { meanPlddt: Number.NEGATIVE_INFINITY } }), true);
    assert.equal(isImpossibleFold({ pdb: good, confidence: { meanPlddt: "87" } }), true);
    assert.equal(isImpossibleFold({ pdb: good, confidence: { meanPlddt: 87.0 } }), false);
  });

  it("has nothing to say of what a model does not give", () => {
    const good = pdb(atom("1.000", "2.000", "3.000"));
    assert.equal(isImpossibleFold({ pdb: good, confidence: undefined }), false);
    assert.equal(isImpossibleFold({ pdb: good, confidence: {} }), false);
    assert.equal(isImpossibleFold({ pdb: undefined, confidence: undefined }), false);
    assert.equal(isImpossibleFold({ pdb: null, confidence: null }), false);
  });
});

it("a model with no confidence head (null, as the native worker sends BioEmu2's) is not refused for it", () => {
  const pdb = "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00  0.00           C\n"
    + "ATOM      2  CA  ALA A   2       4.000   5.000   6.000  1.00  0.00           C\n";
  assert.equal(isImpossibleFold({ pdb, confidence: { meanPlddt: null } }), false);
});
