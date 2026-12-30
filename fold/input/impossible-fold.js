/**
 * A result that cannot be one: coordinates that are not numbers, lie further out than a structure file has columns for or are
 * all one point, or a confidence that is not a number.
 *
 * A driver's bug, a failing card or a kernel that overflowed gives these with no error anywhere, and nothing after them minds. The
 * status line read "pLDDT NaN", the file held NaNs, and the trunk behind them was kept to go on from, so the same fold read NaN
 * again a second later, and again, until a reload. (PR #7, lhallee.)
 */
export const IMPOSSIBLE_FOLD = "The numbers this fold came back with cannot be right, so it has no result. Press Fold to run it"
  + " again. If it happens again, the likely cause is a fault in the GPU or its driver, not the sequence.";

/** Further than these and a coordinate has run out of the 8.3 columns a PDB file gives it. */
const COORDINATE_START = 30;
const COORDINATE_END = 54;
const OCCUPANCY_END = 60;
const TEMP_FACTOR_END = 66;
// wwPDB v3.30 Real(8.3): right-justified in 8 columns, at most 4 characters before "." and 3 fractional digits.
const COORDINATE_FIELD = /^ *(?:(?:\d{1,4}|[+-]\d{1,3})(?:\.\d{0,3})?|[+-]?\.\d{1,3})$/;
// wwPDB v3.30 Real(6.2) for columns 55-60 (occupancy) and 61-66 (tempFactor):
// may be blank (spaces/tabs) or a full 6-column right-justified Real(6.2) value.
// Unlike coordinates (space-only), tabs are permitted in trailing Real(6.2) fields and column 67.
const BLANK_FIELD = /^[ \t]+$/;
const REAL6_2 = /^[ \t]*(?:(?:\d{1,3}|[+-]\d{1,2})(?:\.\d{0,2})?|[+-]?\.\d{1,2})$/;
// Matches "ATOM" followed by whitespace, EOL, or a 7-digit serial overflowing columns 5-11 (e.g. ATOM1000000).
const ATOM_RECORD = /^ATOM(?:\s|\d{7}(?:\s|$)|$)/;
const WHITESPACE = /[ \t]/;

const isAtomRecord = (line) => ATOM_RECORD.test(line) || line.startsWith("HETATM");
const parseCoordinate = (line, from, to) => {
  const raw = line.slice(from, to);
  if (!COORDINATE_FIELD.test(raw)) return Number.NaN;
  return Number(raw);
};
const isValidReal6_2Field = (raw) =>
  BLANK_FIELD.test(raw) || (raw.length === 6 && REAL6_2.test(raw));
const hasMalformedTrailingFields = (line) => {
  if (line.length <= COORDINATE_END) return false;
  if (!isValidReal6_2Field(line.slice(COORDINATE_END, OCCUPANCY_END))) return true;
  if (line.length <= OCCUPANCY_END) return false;
  if (!isValidReal6_2Field(line.slice(OCCUPANCY_END, TEMP_FACTOR_END))) return true;
  return line.length > TEMP_FACTOR_END && !WHITESPACE.test(line[TEMP_FACTOR_END]);
};

function coordinatesAreImpossible(pdb) {
  let firstX;
  let firstY;
  let firstZ;
  let atoms = 0;
  let spread = false;
  for (const line of pdb.split(/\r\n|\r|\n/)) {
    if (!isAtomRecord(line)) continue;
    // Column 30 (index 29) is a reserved blank separating iCode from x; a non-space indicates leftward coordinate overflow.
    if (line.length < COORDINATE_END || line[COORDINATE_START - 1] !== " ") return true;
    const x = parseCoordinate(line, 30, 38);
    const y = parseCoordinate(line, 38, 46);
    const z = parseCoordinate(line, 46, 54);
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return true;
    // Overwide z coordinates (such as 1234.5678 or 1234.567e+25) spill into column 55 while valid 6-column Real(6.2)
    // occupancies (e.g. "100.00", "001.00") may also start at column 55; non-numeric occupancy/tempFactor fields (e.g. NaN) fail too.
    if (hasMalformedTrailingFields(line)) return true;
    if (atoms === 0) {
      firstX = x;
      firstY = y;
      firstZ = z;
    } else {
      spread ||= x !== firstX || y !== firstY || z !== firstZ;
    }
    atoms += 1;
  }
  // A card that hands back nothing but zeros has given a structure with every atom on one point.
  return atoms > 1 && !spread;
}

/** `prediction`: what a fold hands the page, whichever model made it. Where it has no confidence head it has nothing there to read. */
export function isImpossibleFold({ pdb, confidence }) {
  if (typeof pdb === "string" && coordinatesAreImpossible(pdb)) return true;
  // (null: no confidence head - BioEmu2's, which the native worker sends as null - is nothing to read, not a NaN)
  const mean = confidence?.meanPlddt;
  return mean !== undefined && mean !== null && !Number.isFinite(mean);
}
