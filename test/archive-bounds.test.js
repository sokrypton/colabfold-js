// Regression tests for archive and safetensors bounds validation.
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { gzipSync } from "node:zlib";
import { crc32, gunzip, inflateRaw } from "../shared/input/inflate.js";
import { readZip, writeZip } from "../fold/output/zip.js";
import { parseSafetensors } from "../shared/rfd4p/safetensors.js";

function packBits(bitString) {
  const bytes = new Uint8Array(Math.ceil(bitString.length / 8));
  for (let i = 0; i < bitString.length; i += 1) {
    if (bitString[i] === "1") bytes[i >> 3] |= 1 << (i & 7);
  }
  return bytes;
}

function makeSafetensors(headerObj, payloadBytes) {
  const headerBytes = new TextEncoder().encode(JSON.stringify(headerObj));
  const out = new Uint8Array(8 + headerBytes.length + payloadBytes.length);
  new DataView(out.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
  out.set(headerBytes, 8);
  out.set(payloadBytes, 8 + headerBytes.length);
  return out.buffer;
}

describe("inflate and gunzip bounds validation", () => {
  it("rejects non-gzip bytes, unterminated header strings, truncated fields, and corrupt trailers", () => {
    assert.throws(() => gunzip(new TextEncoder().encode("<html>not gzip</html>")), /gzip/);
    // FNAME (flag 8) and FCOMMENT (flag 16) without NUL terminator must throw instead of hanging.
    for (const flag of [8, 16]) {
      const bad = new Uint8Array([0x1f, 0x8b, 8, flag, 0, 0, 0, 0, 0, 0, 0x41, 0x42]);
      assert.throws(() => gunzip(bad), /gzip/);
    }
    // Truncated FEXTRA (flag 4) and FHCRC (flag 2) headers.
    assert.throws(() => gunzip(new Uint8Array([0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0, 0x10, 0x00, 0xaa])), /gzip/);
    assert.throws(() => gunzip(new Uint8Array([0x1f, 0x8b, 8, 2, 0, 0, 0, 0, 0, 0, 0xaa])), /gzip/);

    const valid = new Uint8Array(gzipSync(Buffer.from("hello world")));
    const badCrc = valid.slice();
    badCrc[badCrc.length - 8] ^= 0xff;
    assert.throws(() => gunzip(badCrc), /CRC32/);
    const badSize = valid.slice();
    badSize[badSize.length - 4] ^= 0x01;
    assert.throws(() => gunzip(badSize), /size/);
    assert.throws(() => gunzip(valid.subarray(0, valid.length - 3)), /trailer/);
  });

  it("rejects corrupt stored NLEN, invalid length/distance symbols, empty repeat, and oversubscribed codes", () => {
    // Stored block with NLEN=0x0000 instead of ~3 (0xFFFC)
    const badStored = new Uint8Array([0x01, 0x03, 0x00, 0x00, 0x00, 0x41, 0x42, 0x43]);
    assert.throws(() => inflateRaw(badStored), /stored/);

    // Truncated stored block header (fewer than 4 length/nlen bytes)
    assert.throws(() => inflateRaw(new Uint8Array([0x01, 0x03, 0x00])), /truncated stored/);

    // Fixed Huffman block emitting reserved length symbol 286 (8-bit code 11000110)
    const badSym286 = packBits("1" + "10" + "11000110" + "0000000");
    assert.throws(() => inflateRaw(badSym286), /length symbol/);

    // Dynamic block with hdist=31 (encoded as 30 -> LSB-first "01111")
    const badHdist = packBits("1" + "01" + "00000" + "01111" + "0000" + "000".repeat(4));
    assert.throws(() => inflateRaw(badHdist), /Huffman table size/);

    // Dynamic block starting code-length stream with repeat-previous symbol 16
    const repeatEmpty = packBits(
      "1" + "01"
      + "00000" + "00000" + "0000"
      + "100" + "000" + "000" + "000"
      + "0" + "00"
    );
    assert.throws(() => inflateRaw(repeatEmpty), /repeat/);

    // Dynamic block with oversubscribed code-length Huffman tree (three 1-bit codes)
    const oversub = packBits(
      "1" + "01"
      + "00000" + "00000" + "0000"
      + "100" + "100" + "100" + "000"
    );
    assert.throws(() => inflateRaw(oversub), /oversubscribed/);

    // Dynamic block whose code-length RLE overflows hlit + hdist (258)
    const codeLenOverflow = packBits(
      "1" + "01"
      + "00000" + "00000" + "0000"
      + "000" + "000" + "100" + "000"
      + "0" + "1111111"
      + "0" + "1111111"
    );
    assert.throws(() => inflateRaw(codeLenOverflow), /code lengths overflow/);

    // Fixed Huffman block emitting backreference (len=3, dist=3) before any literal
    const backrefPastStart = packBits("1" + "10" + "0000001" + "00010" + "0000000");
    assert.throws(() => inflateRaw(backrefPastStart), /distance past the start/);

    // Non-Uint8Array rejection
    assert.throws(() => inflateRaw("not bytes"), /Uint8Array/);
    assert.throws(() => inflateRaw([1, 2, 3]), /Uint8Array/);
  });

  it("handles valid multi-member gzip while rejecting cross-member backreferences and trailing garbage", () => {
    const member1 = new Uint8Array(gzipSync(Buffer.from("abc")));
    const member2 = new Uint8Array(gzipSync(Buffer.from("def")));
    const multi = new Uint8Array(member1.length + member2.length);
    multi.set(member1, 0);
    multi.set(member2, member1.length);
    assert.equal(new TextDecoder().decode(gunzip(multi)), "abcdef");

    // Trailing garbage after a valid gzip member must be rejected
    const withGarbage = new Uint8Array(member1.length + 3);
    withGarbage.set(member1, 0);
    withGarbage.set([0x00, 0x01, 0x02], member1.length);
    assert.throws(() => gunzip(withGarbage), /trailing/);

    const withZeroByte = new Uint8Array(member1.length + 1);
    withZeroByte.set(member1, 0);
    assert.throws(() => gunzip(withZeroByte), /trailing/);

    // Second gzip member emitting backreference (len=3, dist=3) before any literal must not read member 1
    const badDeflate = packBits("1" + "10" + "0000001" + "00010" + "0000000");
    const badMember = new Uint8Array(10 + badDeflate.length + 8);
    badMember.set([0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0], 0);
    badMember.set(badDeflate, 10);
    const trailerView = new DataView(badMember.buffer, 10 + badDeflate.length, 8);
    trailerView.setUint32(0, crc32(new TextEncoder().encode("abc")), true);
    trailerView.setUint32(4, 3, true);
    const crossMember = new Uint8Array(member1.length + badMember.length);
    crossMember.set(member1, 0);
    crossMember.set(badMember, member1.length);
    assert.throws(() => gunzip(crossMember), /distance past the start/);
  });
});

describe("zip archive bounds validation", () => {
  it("rejects non-Uint8Array, OOB central directories, and corrupted stored/deflated payloads", async () => {
    await assert.rejects(() => readZip("not bytes"), /not a zip archive/);

    // EOCD pointing to OOB central directory offset
    const oob = new Uint8Array(22);
    const dv = new DataView(oob.buffer);
    dv.setUint32(0, 0x06054b50, true);
    dv.setUint16(10, 1, true);
    dv.setUint32(12, 46, true);
    dv.setUint32(16, 99999, true);
    await assert.rejects(() => readZip(oob), /not a zip archive|damaged/);

    // Corrupt a byte inside a stored ZIP member and verify CRC check rejects it
    const storedArchive = await writeZip([["a.txt", "hello world"]], { store: true });
    const corruptedStored = storedArchive.slice();
    const textAt = new TextDecoder().decode(corruptedStored).indexOf("hello world");
    assert.ok(textAt > 0);
    corruptedStored[textAt] ^= 0xff;
    await assert.rejects(() => readZip(corruptedStored), /checksum/);

    // Corrupt the expected CRC in a deflated ZIP member and verify checksum rejects it
    const deflatedArchive = await writeZip([["a.txt", "ACDEFGHIKL".repeat(40)]]);
    const corruptedCrc = deflatedArchive.slice();
    const cdOffset = new DataView(corruptedCrc.buffer).getUint32(corruptedCrc.length - 6, true);
    corruptedCrc[cdOffset + 16] ^= 0xff;
    await assert.rejects(() => readZip(corruptedCrc), /checksum/);
  });

  it("validates EOCD against spoofed comment signatures while allowing ZIP64 locator gaps", async () => {
    const archive = await writeZip([["a.txt", "payload"]], { store: true });
    const fake = new Uint8Array(22);
    new DataView(fake.buffer).setUint32(0, 0x06054b50, true);
    const withComment = new Uint8Array(archive.length + fake.length);
    withComment.set(archive, 0);
    withComment.set(fake, archive.length);
    new DataView(withComment.buffer).setUint16(archive.length - 2, fake.length, true);
    assert.equal((await readZip(withComment)).get("a.txt"), "payload");

    // Optional ZIP64 locator between central directory and EOCD remains readable
    const eocdOffset = archive.length - 22;
    const locator = new Uint8Array(20);
    new DataView(locator.buffer).setUint32(0, 0x07064b50, true);
    const withGap = new Uint8Array(archive.length + locator.length);
    withGap.set(archive.subarray(0, eocdOffset), 0);
    withGap.set(locator, eocdOffset);
    withGap.set(archive.subarray(eocdOffset), eocdOffset + locator.length);
    assert.equal((await readZip(withGap)).get("a.txt"), "payload");

    // 2-entry ZIP with ZIP64 locator and a comment containing a 22-byte spoofed non-empty EOCD
    const two = await writeZip([["a.txt", "alpha"], ["b.txt", "beta"]], { store: true });
    const twoEocdAt = two.length - 22;
    const realCdOffset = new DataView(two.buffer).getUint32(twoEocdAt + 16, true);
    const firstEntrySize = 46 + "a.txt".length;
    const spoofed = new Uint8Array(22);
    const spoofedView = new DataView(spoofed.buffer);
    spoofedView.setUint32(0, 0x06054b50, true);
    spoofedView.setUint16(8, 1, true);
    spoofedView.setUint16(10, 1, true);
    spoofedView.setUint32(12, firstEntrySize, true);
    spoofedView.setUint32(16, realCdOffset, true);
    spoofedView.setUint16(20, 0, true);

    const realEocdWithComment = two.slice(twoEocdAt);
    new DataView(realEocdWithComment.buffer).setUint16(20, spoofed.length, true);
    const withLocatorAndSpoof = new Uint8Array(twoEocdAt + locator.length + realEocdWithComment.length + spoofed.length);
    withLocatorAndSpoof.set(two.subarray(0, twoEocdAt), 0);
    withLocatorAndSpoof.set(locator, twoEocdAt);
    withLocatorAndSpoof.set(realEocdWithComment, twoEocdAt + locator.length);
    withLocatorAndSpoof.set(spoofed, twoEocdAt + locator.length + realEocdWithComment.length);
    const both = await readZip(withLocatorAndSpoof);
    assert.equal(both.size, 2);
    assert.equal(both.get("a.txt"), "alpha");
    assert.equal(both.get("b.txt"), "beta");
  });

  it("rejects truncated local headers, truncated member payloads, and central-directory entry overflow", async () => {
    const base = await writeZip([["a.txt", "hello"]], { store: true });
    const cdOffset = new DataView(base.buffer).getUint32(base.length - 6, true);

    // Truncated local header (localAt + 30 > bytes.length)
    const badLocal = base.slice();
    new DataView(badLocal.buffer).setUint32(cdOffset + 42, badLocal.length - 10, true);
    await assert.rejects(() => readZip(badLocal), /damaged local header/);

    // Truncated member payload (dataAt + compressedSize > bytes.length)
    const truncPayload = base.slice();
    new DataView(truncPayload.buffer).setUint32(cdOffset + 20, truncPayload.length, true);
    await assert.rejects(() => readZip(truncPayload), /truncated/);

    // Central-directory entry overflow (nextAt > centralEnd)
    const cdOverflow = base.slice();
    new DataView(cdOverflow.buffer).setUint16(cdOffset + 32, 100, true);
    await assert.rejects(() => readZip(cdOverflow), /directory is damaged/);
  });
});

describe("safetensors bounds validation", () => {
  const cases = [
    ["short buffer", new ArrayBuffer(4)],
    ["huge header length", (() => {
      const b = new ArrayBuffer(16);
      new DataView(b).setBigUint64(0, 1000n, true);
      return b;
    })()],
    ["non-object JSON header", (() => {
      const h = new TextEncoder().encode("[]");
      const out = new Uint8Array(8 + h.length);
      new DataView(out.buffer).setBigUint64(0, BigInt(h.length), true);
      out.set(h, 8);
      return out.buffer;
    })()],
    ["negative data_offsets", makeSafetensors({ x: { dtype: "U8", shape: [8], data_offsets: [-8, 0] } }, new Uint8Array(8))],
    ["reversed data_offsets", makeSafetensors({ x: { dtype: "U8", shape: [0], data_offsets: [8, 4] } }, new Uint8Array(8))],
    ["out-of-bounds unaligned offsets", makeSafetensors({ x: { dtype: "F32", shape: [10], data_offsets: [1, 41] } }, new Uint8Array(8)), /safetensors/],
    ["shape/byte mismatch", makeSafetensors({ x: { dtype: "F32", shape: [10], data_offsets: [0, 8] } }, new Uint8Array(8)), /safetensors/],
    ["prototype property dtype toString", makeSafetensors({ x: { dtype: "toString", shape: [1], data_offsets: [0, 4] } }, new Uint8Array(8)), /unsupported safetensors dtype/],
  ];
  for (const [label, buf, pattern = /safetensors/] of cases) {
    it(`rejects ${label}`, () => {
      assert.throws(() => parseSafetensors(buf), pattern);
    });
  }

  it("parses valid aligned/unaligned F16, BF16, I64, 0-D scalar, empty EOF tensor, and __proto__ key safely", () => {
    const payload = new Uint8Array(34);
    const dv = new DataView(payload.buffer);
    // [0..4): aligned F16 [1.5, -2.25]
    dv.setUint16(0, 0x3e00, true);
    dv.setUint16(2, 0xc080, true);
    // [4..5): U8 pad
    payload[4] = 7;
    // [5..9): unaligned F16 [0.5, 3.0]
    dv.setUint16(5, 0x3800, true);
    dv.setUint16(7, 0x4200, true);
    // [9..13): BF16 [1.5, -4.0]
    dv.setUint16(9, 0x3fc0, true);
    dv.setUint16(11, 0xc080, true);
    // [13..29): I64 [42, -1000]
    dv.setBigInt64(13, 42n, true);
    dv.setBigInt64(21, -1000n, true);
    // [29..33): 0-D scalar F32 3.25
    dv.setFloat32(29, 3.25, true);
    // [33..34): U8 for "__proto__" key
    payload[33] = 99;

    const headerParts = [
      '"__metadata__":{"format":"pt"}',
      '"f16_aligned":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}',
      '"pad":{"dtype":"U8","shape":[1],"data_offsets":[4,5]}',
      '"f16_unaligned":{"dtype":"F16","shape":[2],"data_offsets":[5,9]}',
      '"bf16":{"dtype":"BF16","shape":[2],"data_offsets":[9,13]}',
      '"i64":{"dtype":"I64","shape":[2],"data_offsets":[13,29]}',
      '"scalar":{"dtype":"F32","shape":[],"data_offsets":[29,33]}',
      '"__proto__":{"dtype":"U8","shape":[1],"data_offsets":[33,34]}',
      '"empty_eof":{"dtype":"F32","shape":[0],"data_offsets":[34,34]}',
    ];
    let headerStr = `{${headerParts.join(",")}}`;
    if (headerStr.length % 2 !== 0) headerStr += " ";
    const headerBytes = new TextEncoder().encode(headerStr);
    assert.equal((8 + headerBytes.length) % 2, 0);

    const file = new Uint8Array(8 + headerBytes.length + payload.length);
    new DataView(file.buffer).setBigUint64(0, BigInt(headerBytes.length), true);
    file.set(headerBytes, 8);
    file.set(payload, 8 + headerBytes.length);

    const { tensors, metadata } = parseSafetensors(file.buffer);
    assert.deepEqual(metadata, { format: "pt" });
    assert.equal(Object.getPrototypeOf(tensors), null);
    assert.deepEqual([...tensors.f16_aligned.data], [1.5, -2.25]);
    assert.deepEqual([...tensors.f16_unaligned.data], [0.5, 3.0]);
    assert.deepEqual([...tensors.bf16.data], [1.5, -4.0]);
    assert.deepEqual([...tensors.i64.data], [42, -1000]);
    assert.deepEqual(tensors.scalar.shape, []);
    assert.deepEqual([...tensors.scalar.data], [3.25]);
    assert.deepEqual(tensors.empty_eof.shape, [0]);
    assert.equal(tensors.empty_eof.data.length, 0);
    assert.equal(Object.hasOwn(tensors, "__proto__"), true);
    assert.deepEqual([...tensors["__proto__"].data], [99]);
    assert.equal(({}).shape, undefined);
  });
});
