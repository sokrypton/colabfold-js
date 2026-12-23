import { describe, expect, it } from "./harness.js";
import { boltzLocalStarts, boltzOffsetMap } from "../fold/output/align.js";
import { buildTemplate, gemmiMatchString, templateDropReason } from "../fold/input/template-source.js";
import { BOLTZ2, ALPHAFOLD3, templatePolicyFor } from "../shared/af3/dialect.js";
import { GAP_AATYPE } from "../shared/af3/featurise/template-input.js";

// Every expectation here is stock Boltz 2.2.1's own: get_local_alignments (Biopython 1.84) for the starts, and
// process_template_features's offset walk for the map - colabfold-cpp featurise/boltz_template_offsets_test.cpp is the twin
const AA = "ACDEFGHIKLMNPQRSTVWY";
function lcg(n, seed) {
  let x = seed, out = "";
  for (let k = 0; k < n; k += 1) { x = (x * 1103515245 + 12345) % 2 ** 31; out += AA[Math.floor(x / 65536) % 20]; }
  return out;
}
const sorted = (map) => [...map].sort((a, b) => a[0] - b[0]);
const range = (from, to, offset = 0) => Array.from({ length: to - from }, (_, k) => [from + k, from + k + offset]);

describe("Boltz-2's template alignment", () => {
  it("starts every optimal local alignment where Biopython does, in its order", () => {
    expect(boltzLocalStarts("WWW", "WA")).toEqual([[0, 0], [1, 0], [2, 0]]);
    expect(boltzLocalStarts("AACDEFW", "VACDEFL")).toEqual([[1, 1]]);
    expect(boltzLocalStarts("AC", "ACAC")).toEqual([[0, 0], [0, 2]]);
    expect(boltzLocalStarts("MKXXLV", "MKSELV")).toEqual([[0, 0]]);
    expect(boltzLocalStarts("A", "W")).toEqual([]);
  });

  it("extends each alignment's offset over every residue the chains share, the later one winning", () => {
    expect(sorted(boltzOffsetMap("AACDEFW", "VACDEFL"))).toEqual(range(0, 7));
    expect(sorted(boltzOffsetMap("ACDEF", "CDE"))).toEqual(range(1, 4, -1));
    expect(sorted(boltzOffsetMap("CDE", "ACDEF"))).toEqual(range(0, 3, 1));
    expect(sorted(boltzOffsetMap("AC", "ACAC"))).toEqual([[0, 2], [1, 3]]);
    expect(sorted(boltzOffsetMap("WWW", "WA"))).toEqual([[0, 0], [1, 0], [2, 0]]);
    expect(boltzOffsetMap("A", "W").size).toBe(0);
  });

  it("takes a -1000 gap where two 260-residue blocks pay for it, and reads only its start's offset", () => {
    const a = lcg(260, 1), b = lcg(260, 2);
    expect(boltzLocalStarts(a + b, `${a}G${b}`)).toEqual([[0, 0]]);
    expect(sorted(boltzOffsetMap(a + b, `${a}G${b}`))).toEqual(range(0, 520));
  });

  it("aligns a full sequence to the residues as gemmi does, an expected gap free where the chain breaks", () => {
    // (gemmi 0.6.5's own match strings: an unresolved residue between two that are not bonded, and one where they are)
    const residue = (resName, x) => ({ resName, atoms: new Map([["N", [x, 0, 0]], ["CA", [x + 1.46, 0, 0]], ["C", [x + 2.5, 0, 0]]]) });
    const chain = (names, gapAt, step) => names.map((name, k) => residue(name, k * 3.83 + (k >= gapAt ? step : 0)));
    expect(gemmiMatchString(["ALA", "GLY", "SER", "THR", "VAL"], chain(["ALA", "GLY", "THR", "VAL"], 2, 4))).toBe("|| ||");
    expect(gemmiMatchString(["MET", "ALA", "GLY"], chain(["ALA", "GLY"], 9, 0))).toBe(" ||");
    expect(gemmiMatchString(["ALA", "GLY"], chain(["ALA", "TRP"], 9, 0))).toBe("|.");
  });

  it("refuses a letter outside the BLASTP alphabet", () => {
    expect(() => boltzLocalStarts("AC1", "AC")).toThrow(/outside Boltz-2's BLASTP alphabet/);
  });

  it("is boltz2's policy alone, and drops a hit with nothing aligned", () => {
    expect(templatePolicyFor(BOLTZ2).realign).toBe("boltz_offset");
    expect(templatePolicyFor(ALPHAFOLD3).realign).toBe(undefined);
    const atom = (serial, name, resName, resSeq, x) => `ATOM  ${String(serial).padStart(5)} ${name.padEnd(4)} ${resName} A`
      + `${String(resSeq).padStart(4)}    ${x.toFixed(3).padStart(8)}${(0).toFixed(3).padStart(8)}${(0).toFixed(3).padStart(8)}  1.00 90.00`;
    const residues = ["ALA", "ALA", "ALA"].flatMap((name, r) => ["N", "CA", "C", "O", "CB"].map((n, s) =>
      atom(r * 5 + s + 1, n, name, r + 1, r * 3.8 + s * 0.1))).join("\n") + "\nEND\n";
    const text = `${"SEQRES   1 A    3  ALA ALA ALA".padEnd(80)}\n${residues}`;
    const policy = templatePolicyFor(BOLTZ2);
    // (Boltz-2 reads a template through its SEQRES, and its parse_polymer fails on a PDB without one)
    expect(() => buildTemplate({ text: residues, chain: "A", query: "AAA", tokens: 3, policy })).toThrow(/lists no sequence/);
    expect(buildTemplate({ text, chain: "A", query: "WWW", tokens: 3, policy })).toBe(null);
    expect(templateDropReason(policy)).toBe("no local alignment to its query chain");
    // (an alanine query aligns at offset 0 and past it: the template's three residues on query 1..3)
    const built = buildTemplate({ text, chain: "A", query: "WAAA", tokens: 4, policy });
    expect(Array.from(built.slot.aatype)).toEqual([GAP_AATYPE, 0, 0, 0]);
  });
});
