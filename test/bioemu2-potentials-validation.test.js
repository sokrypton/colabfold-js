import { describe, expect, it } from "./harness.js";
import {
  exponential,
  piecewise,
  linear,
  potentialSpecs,
  stepParameters,
  guidanceInterval,
  hostTables,
} from "../shared/bioemu2/potentials.js";
import { geometryBounds, emptyLigandTables } from "../shared/bioemu2/steering-tables.js";
import { steeredSample, fkcSample } from "../shared/bioemu2/sampler.js";

function minimalTables() {
  return {
    atom_pad_mask: new Uint8Array([1, 1]),
    atom_chain_id: new Int32Array([0, 0]),
    atom_vdw_radius: new Float32Array([1.7, 1.7]),
    chain_sizes: new Int32Array([2]),
    symmetric_chain_index: [],
    interchain_steric_atom_mask: new Uint8Array([0, 0]),
    interchain_bonded_pair_key: [],
    polymer_steric_atom_mask: new Uint8Array([1, 1]),
    polymer_bonded_pair_key: [],
    polymer_local_clash_index: [new Int32Array(0), new Int32Array(0)],
    bond_index: [new Int32Array([0]), new Int32Array([1])],
    bond_ref: [[1.5, 1.5, 0.02]],
    angle_index: [new Int32Array(0), new Int32Array(0), new Int32Array(0)],
    angle_ref: [],
    ...emptyLigandTables(),
  };
}

function minimalDraws() {
  const identity = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const zero3 = new Float64Array([0, 0, 0]);
  const zero6 = new Float64Array([0, 0, 0, 2, 0, 0]);
  return {
    x0: () => [Float64Array.from(zero6)],
    step: () => ({ rot: [identity], trans: [zero3], eps: [new Float64Array(6)] }),
    uniform: (_k, groups) => new Float64Array(groups).fill(0.5),
  };
}

describe("BioEmu2 schedule numerical stability", () => {
  it("keeps exponential finite for large and tiny alpha without NaN or overflow", () => {
    const bigPos = exponential(1.0, 5.0, 1000.0);
    expect(bigPos(0.0)).toBe(1.0);
    expect(bigPos(1.0)).toBe(5.0);
    expect(Number.isFinite(bigPos(0.5))).toBe(true);
    expect(Number.isFinite(bigPos(0.8))).toBe(true);
    expect(bigPos(0.8) >= 1.0 && bigPos(0.8) <= 5.0).toBe(true);
    expect(bigPos(0.999) > 1.0 && bigPos(0.999) < 5.0).toBe(true);

    const bigNeg = exponential(1.0, 5.0, -1000.0);
    expect(bigNeg(0.0)).toBe(1.0);
    expect(bigNeg(0.5)).toBe(5.0);
    expect(bigNeg(1.0)).toBe(5.0);

    const tiny = exponential(1.0, 5.0, 1e-17);
    expect(tiny(0.5)).toBeCloseTo(3.0, 12);

    const wide = exponential(-1e308, 1e308, 1e-10);
    expect(Number.isFinite(wide(0.5))).toBe(true);

    expect(Number.isNaN(bigPos(NaN))).toBe(true);
  });

  it("handles degenerate linear start_t === end_t and NaN inputs", () => {
    const point = linear(0.5, 0.5, 0.25, 0.75);
    expect(point(0.5)).toBe(0.25);
    expect(point(0.4)).toBe(0.0);
    expect(point(0.6)).toBe(0.0);
    expect(Number.isNaN(point(NaN))).toBe(true);
    expect(Number.isNaN(linear(NaN, 0.5, 0.1, 0.2)(0.2))).toBe(true);
  });

  it("validates piecewise lengths, isolates caller mutation, and propagates NaN", () => {
    expect(() => piecewise([0.3, 0.7], [0.2, 0.1])).toThrow();
    expect(() => piecewise([], [])).toThrow();
    const thresholds = [0.5];
    const values = [0.2, 0.0];
    const fn = piecewise(thresholds, values);
    thresholds.push(0.9);
    values.pop();
    expect(fn(0.2)).toBe(0.2);
    expect(fn(0.8)).toBe(0.0);
    expect(Number.isNaN(fn(NaN))).toBe(true);
  });
});

describe("BioEmu2 potentialSpecs, stepParameters, and guidanceInterval validation", () => {
  it("rejects malformed mappings, prototype-key schedules, bad constants, and sparse arrays", () => {
    expect(() => potentialSpecs(null)).toThrow();
    expect(() => potentialSpecs([])).toThrow();
    expect(() => potentialSpecs(new Date())).toThrow();
    expect(() => potentialSpecs({ potentials: "not-a-list" })).toThrow();
    expect(() => potentialSpecs({ potentials: [null] })).toThrow();

    const sparsePotentials = [];
    sparsePotentials.length = 1;
    expect(() => potentialSpecs({ potentials: sparsePotentials })).toThrow();

    expect(() => potentialSpecs({ potentials: [{ parameters: { buffer: 0.5 } }] })).toThrow();
    expect(() => potentialSpecs({ potentials: [{ _target_: "   ", parameters: { buffer: 0.5 } }] })).toThrow();
    expect(() => potentialSpecs({
      potentials: [{ _target_: "ChiralAtomPotential", parameters: [0.5] }],
    })).toThrow();

    for (const badVal of [NaN, Infinity, -Infinity, "0.5", true, null, [0.5]]) {
      expect(() => potentialSpecs({
        potentials: [{ _target_: "ChiralAtomPotential", parameters: { buffer: badVal } }],
      })).toThrow();
    }

    expect(() => potentialSpecs({
      potentials: [{ _target_: "ChiralAtomPotential", parameters: { buffer: { _target_: "toString" } } }],
    })).toThrow();
    expect(() => potentialSpecs({
      potentials: [{ _target_: "ChiralAtomPotential", parameters: { buffer: { _target_: "constructor" } } }],
    })).toThrow();
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "ChiralAtomPotential",
        parameters: { buffer: { _target_: "LinearInterpolation", start_t: 0.9, end_t: 0.1, start_val: 0.2 } },
      }],
    })).toThrow();

    const sparseValues = [0.2, , 0.0];
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "ChiralAtomPotential",
        parameters: {
          buffer: { _target_: "PiecewiseStepFunction", thresholds: [0.3, 0.7], values: sparseValues },
        },
      }],
    })).toThrow();
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "ChiralAtomPotential",
        parameters: {
          buffer: { _target_: "PiecewiseStepFunction", thresholds: [0.3, 0.7], values: [0.2, 0.1] },
        },
      }],
    })).toThrow();
  });

  it("validates constant guidance_interval and sigma_tolerance bounds at load time", () => {
    for (const badInterval of [0, -1, 0.5, 2147483648, 1e20]) {
      expect(() => potentialSpecs({
        potentials: [{
          _target_: "ChiralAtomPotential",
          parameters: { buffer: 0.5, guidance_interval: badInterval },
        }],
      })).toThrow();
    }

    for (const badTol of [-0.1, NaN, Infinity, 1e39, "10", undefined]) {
      expect(() => potentialSpecs({
        potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: badTol }],
      })).toThrow();
    }

    const okZero = potentialSpecs({
      potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: 0.0 }],
    });
    expect(okZero[0][2]).toEqual({ sigma_tolerance: 0.0 });

    const nullProto = Object.assign(Object.create(null), {
      potentials: [Object.assign(Object.create(null), {
        _target_: "ChiralAtomPotential",
        parameters: Object.assign(Object.create(null), { buffer: 0.5 }),
      })],
    });
    const parsed = potentialSpecs(nullProto);
    expect(parsed[0][0]).toBe("ChiralAtomPotential");
    expect(stepParameters(0.5, parsed).buffer[0]).toBe(0.5);
  });

  it("rejects non-finite float32 overflow in stepParameters", () => {
    const overflowSpecs = potentialSpecs({
      potentials: [{ _target_: "ChiralAtomPotential", parameters: { buffer: 1e39 } }],
    });
    expect(() => stepParameters(0.5, overflowSpecs)).toThrow();

    const nanWeightSpecs = [["ChiralAtomPotential", { buffer: 0.5, guidance_weight: () => NaN }, {}]];
    expect(() => stepParameters(0.5, nanWeightSpecs)).toThrow();
  });

  it("validates guidanceInterval directly and skips inactive scheduled specs in steeredSample", async () => {
    const zeroDirect = [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: 0 }, {}]];
    const negDirect = [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: -2 }, {}]];
    const fracDirect = [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: 0.5 }, {}]];
    // Direct guidanceInterval (prm omitted) matches C++ steer.h: rejects < 1, > INT32_MAX, and non-finite.
    expect(() => guidanceInterval(0.5, zeroDirect)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, negDirect)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, fracDirect)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: 2147483648 }, {}]])).toThrow();
    expect(() => guidanceInterval(0.5, [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: -2147483649 }, {}]])).toThrow();
    expect(() => guidanceInterval(0.5, [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: Symbol("bad") }, {}]])).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: Object.create(null) }, {}]])).toThrow(/invalid guidance_interval/);
    // With active prm.guidance_weight, interval < 1 is rejected.
    const activePrm = { guidance_weight: [0.1] };
    expect(() => guidanceInterval(0.5, zeroDirect, activePrm, 1)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, negDirect, activePrm, 1)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, fracDirect, activePrm, 1)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, zeroDirect, { guidance_weight: [NaN] }, 1)).toThrow(/guidance_weight/);
    expect(() => guidanceInterval(0.5, zeroDirect, { guidance_weight: ["0"] }, 1)).toThrow(/guidance_weight/);

    const gatedSpecs = potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 10.0,
        parameters: {
          guidance_weight: { _target_: "LinearInterpolation", start_t: 0.6, end_t: 0.1, start_val: 0.1, end_val: 0.1 },
          guidance_interval: { _target_: "LinearInterpolation", start_t: 0.6, end_t: 0.1, start_val: 2, end_val: 2 },
        },
      }],
    });
    const prmOff = stepParameters(0.8, gatedSpecs);
    expect(prmOff.guidance_weight[0]).toBe(0);
    expect(guidanceInterval(0.8, gatedSpecs, prmOff, 1)).toEqual([0]);

    const prmOn = stepParameters(0.5, gatedSpecs);
    expect(guidanceInterval(0.5, gatedSpecs, prmOn, 2)).toEqual([2]);

    const tables = hostTables(minimalTables(), gatedSpecs);
    const out = await steeredSample({
      denoise: async (noisy) => noisy.map((v) => Float64Array.from(v)),
      tables,
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      align: (x) => Float64Array.from(x),
      numSteps: 4,
      resamplingInterval: null,
      numGdSteps: 2,
      specs: gatedSpecs,
    });
    expect(out.length).toBe(1);

    const activeZeroInterval = potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 10.0,
        parameters: {
          guidance_weight: 0.1,
          guidance_interval: { _target_: "LinearInterpolation", start_t: 0.3, end_t: 0.1, start_val: 1, end_val: 1 },
        },
      }],
    });
    let activeZeroErr = null;
    try {
      await steeredSample({
        denoise: async (noisy) => noisy.map((v) => Float64Array.from(v)),
        tables: hostTables(minimalTables(), activeZeroInterval),
        mask: new Uint8Array([1, 1]),
        particles: 1,
        draws: minimalDraws(),
        align: (x) => Float64Array.from(x),
        numSteps: 4,
        resamplingInterval: null,
        numGdSteps: 2,
        specs: activeZeroInterval,
      });
    } catch (err) {
      activeZeroErr = err;
    }
    expect(activeZeroErr instanceof Error).toBe(true);
    expect(activeZeroErr.message).toMatch(/invalid guidance_interval/);

    // When numGdSteps === 0, or on the final step k === last where GD never runs,
    // a scheduled guidance_interval that evaluates to 0 with nonzero guidance_weight does not throw.
    const finalZeroInterval = potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 10.0,
        parameters: {
          guidance_weight: 0.1,
          guidance_interval: { _target_: "LinearInterpolation", start_t: 1.0, end_t: 0.1, start_val: 1, end_val: 1 },
        },
      }],
    });
    const outNoGd = await steeredSample({
      denoise: async (noisy) => noisy.map((v) => Float64Array.from(v)),
      tables: hostTables(minimalTables(), activeZeroInterval),
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      align: (x) => Float64Array.from(x),
      numSteps: 4,
      resamplingInterval: null,
      numGdSteps: 0,
      specs: activeZeroInterval,
    });
    expect(outNoGd.length).toBe(1);
    const outFinalZero = await steeredSample({
      denoise: async (noisy) => noisy.map((v) => Float64Array.from(v)),
      tables: hostTables(minimalTables(), finalZeroInterval),
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      align: (x) => Float64Array.from(x),
      numSteps: 4,
      resamplingInterval: null,
      numGdSteps: 2,
      specs: finalZeroInterval,
    });
    expect(outFinalZero.length).toBe(1);

    // Invalid guidance_interval throws before draws.step() or denoise() runs on that step.
    let stepCalls = 0;
    let denoiseCalls = 0;
    const baseDraws = minimalDraws();
    let preOrderErr = null;
    try {
      await steeredSample({
        denoise: async (noisy) => {
          denoiseCalls += 1;
          return noisy.map((v) => Float64Array.from(v));
        },
        tables: hostTables(minimalTables(), activeZeroInterval),
        mask: new Uint8Array([1, 1]),
        particles: 1,
        draws: {
          ...baseDraws,
          step(k) {
            stepCalls += 1;
            return baseDraws.step(k);
          },
        },
        align: (x) => Float64Array.from(x),
        numSteps: 4,
        resamplingInterval: null,
        numGdSteps: 2,
        specs: activeZeroInterval,
      });
    } catch (err) {
      preOrderErr = err;
    }
    expect(preOrderErr instanceof Error).toBe(true);
    expect(preOrderErr.message).toMatch(/invalid guidance_interval/);
    expect(stepCalls).toBe(0);
    expect(denoiseCalls).toBe(0);
  });

  it("enforces exact FLT_MAX parity, extreme schedule range, dense arrays, and strict piecewise/geometryBounds", () => {
    const FLT_MAX = 3.4028234663852886e+38;
    const HALF_ULP_ABOVE_FLT_MAX = 3.4028235e+38;
    expect(Math.fround(HALF_ULP_ABOVE_FLT_MAX)).toBe(FLT_MAX);

    // Exact FLT_MAX is accepted; half-ULP above FLT_MAX is rejected to match C++ steer.h.
    const fltMaxSpecs = potentialSpecs({
      potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: FLT_MAX, parameters: {} }],
    });
    expect(fltMaxSpecs.length).toBe(1);
    expect(() => potentialSpecs({
      potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: HALF_ULP_ABOVE_FLT_MAX, parameters: {} }],
    })).toThrow();
    expect(() => stepParameters(0.5, [["BondLengthPotential", { guidance_weight: HALF_ULP_ABOVE_FLT_MAX }, { sigma_tolerance: 10 }]])).toThrow();
    expect(() => geometryBounds([0, 1e30, 1], HALF_ULP_ABOVE_FLT_MAX)).toThrow();
    const angleBounds = geometryBounds([120, 120, 10], 10, true);
    expect(angleBounds.length).toBe(2);
    expect(() => geometryBounds(["120", 120, 10], 10, true)).toThrow();
    expect(() => geometryBounds([120, , 10], 10, true)).toThrow();

    // Extreme-range exponential avoids premature underflow on alpha * (t - 1) < -700,
    // and linear avoids overflow NaN on huge spans/values.
    const expExtreme = exponential(0, 1e308, 1500)(0.5);
    expect(Number.isFinite(expExtreme)).toBe(true);
    expect(expExtreme).toBeGreaterThan(1e-18);
    expect(expExtreme).toBeLessThan(2e-18);
    expect(linear(1e308, -1e308, 1, 5)(0)).toBe(3);
    expect(linear(1e308, -1e308, 1, 2)(0)).toBe(1.5);
    expect(linear(1e308, -1e308, 1, 5)(0.9e308)).toBeCloseTo(1.2, 12);
    expect(linear(1, 0, 1e308, -1e308)(1)).toBe(1e308);
    expect(linear(1, 0, 1e308, -1e308)(0.5)).toBe(0);
    expect(Number.isNaN(piecewise([0.5], [1, 2])(undefined))).toBe(true);
    expect(Number.isNaN(linear(0.5, 0.5, 1, 2)(undefined))).toBe(true);
    expect(Number.isNaN(exponential(1, 2, 0)(undefined))).toBe(true);

    // Direct piecewise() rejects sparse holes, non-finite elements, and getter length mutation.
    expect(() => piecewise([, ], [0.2, 0.0])).toThrow(/must not be sparse/);
    expect(() => piecewise([NaN], [0.2, 0.0])).toThrow(/must be a finite number/);
    expect(() => piecewise([0.5], [0.2, , ])).toThrow(/must not be sparse/);
    const mutVals = [0.2, 0.0];
    const mutThresh = [];
    Object.defineProperty(mutThresh, 0, {
      enumerable: true,
      get() {
        mutVals.push(0.5);
        return 0.5;
      },
    });
    expect(() => piecewise(mutThresh, mutVals)).toThrow(/values\.length === thresholds\.length \+ 1/);

    // Single-read getters in potentialSpecs cannot bypass list validation across repeated reads.
    let potCalls = 0;
    const mutRaw = {};
    Object.defineProperty(mutRaw, "potentials", {
      enumerable: true,
      get() {
        potCalls += 1;
        return potCalls <= 2
          ? [{ _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: {} }]
          : [];
      },
    });
    const mutSpecs = potentialSpecs(mutRaw);
    expect(mutSpecs.length).toBe(1);
    expect(potCalls).toBe(1);

    let listCalls = 0;
    const mutSched = { _target_: "PiecewiseStepFunction", values: [0.2, 0.0] };
    Object.defineProperty(mutSched, "thresholds", {
      enumerable: true,
      get() {
        listCalls += 1;
        return listCalls === 1 ? [0.5] : "not-an-array";
      },
    });
    const mutSchedSpecs = potentialSpecs({
      potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: { guidance_weight: mutSched } }],
    });
    expect(mutSchedSpecs.length).toBe(1);
    expect(listCalls).toBe(1);

    // Sparse arrays in potentialSpecs / PiecewiseStepFunction cannot inherit from Array.prototype.
    const sparsePots = new Array(1);
    const sparseVals = [0.2, undefined];
    delete sparseVals[1];
    const origProto0 = Object.getOwnPropertyDescriptor(Array.prototype, 0);
    const origProto1 = Object.getOwnPropertyDescriptor(Array.prototype, 1);
    Object.defineProperty(Array.prototype, 0, {
      value: { _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: {} },
      writable: true,
      configurable: true,
    });
    Object.defineProperty(Array.prototype, 1, { value: 0.0, writable: true, configurable: true });
    try {
      expect(() => potentialSpecs({ potentials: sparsePots })).toThrow(/must not be sparse/);
      expect(() => potentialSpecs({
        potentials: [{
          _target_: "BondLengthPotential",
          sigma_tolerance: 10,
          parameters: {
            guidance_weight: { _target_: "PiecewiseStepFunction", thresholds: [0.5], values: sparseVals },
          },
        }],
      })).toThrow(/must not be sparse/);
    } finally {
      if (origProto0) Object.defineProperty(Array.prototype, 0, origProto0);
      else delete Array.prototype[0];
      if (origProto1) Object.defineProperty(Array.prototype, 1, origProto1);
      else delete Array.prototype[1];
    }
  });
});

describe("BioEmu2 geometryBounds float32 validation", () => {
  it("rejects invalid sigma_tolerance and float32 bound overflow", () => {
    for (const badTol of [-1, -1e-50, -(2 ** -150), -Number.MIN_VALUE, NaN, Infinity, 1e39, "10"]) {
      expect(() => geometryBounds([1.5, 1.5, 0.02], badTol)).toThrow(/sigma_tolerance/);
    }
    expect(() => geometryBounds([1.5, 1.5, 10.0], 1e38)).toThrow(/finite float32/);
    expect(() => geometryBounds([1.5, 1e38, 1e38], 3.0)).toThrow(/finite float32/);
    expect(() => geometryBounds([120, 120, 1e38], 300.0, true)).toThrow(/finite float32/);

    const [lo, hi] = geometryBounds([1.5, 1.5, 0.02], 10.0);
    expect(lo).toBeCloseTo(1.3, 6);
    expect(hi).toBeCloseTo(1.7, 6);

    // v4: negative sigma, pre-scaling float32 overflow in degree angles, and getter mutation of reference.length.
    expect(() => geometryBounds([1.5, 1.5, -0.02], 10.0)).toThrow(/sigma/);
    expect(() => geometryBounds([120, 120, -1], 10.0, true)).toThrow(/sigma/);
    expect(() => geometryBounds([1e39, 120, 1], 1.0, true)).toThrow(/finite float32/);
    expect(() => geometryBounds([120, 1e39, 1], 1.0, true)).toThrow(/finite float32/);
    expect(() => geometryBounds([120, 120, 1e39], 0.0, true)).toThrow(/finite float32/);
    const shrinkRef = [];
    Object.defineProperty(shrinkRef, 0, {
      enumerable: true,
      get() {
        shrinkRef.length = 1;
        return 1.5;
      },
    });
    shrinkRef[1] = 1.5;
    shrinkRef[2] = 0.02;
    expect(() => geometryBounds(shrinkRef, 10.0)).toThrow(/3-element array/);
    const growRef = [];
    Object.defineProperty(growRef, 0, {
      enumerable: true,
      get() {
        growRef.push(9.9);
        return 1.5;
      },
    });
    growRef[1] = 1.5;
    growRef[2] = 0.02;
    expect(() => geometryBounds(growRef, 10.0)).toThrow(/3-element array/);
  });

  it("handles negative large alpha exponential, exact/infinite linear endpoints, and setter-polluted Object.prototype", () => {
    // v4: negative large alpha exponential preserves precision near end without catastrophic cancellation or premature underflow.
    const expNegLarge = exponential(0, 1e308, -1500)(0.5);
    expect(Number.isFinite(expNegLarge)).toBe(true);
    expect(expNegLarge).toBe(1e308);
    const expNegSmallDelta = exponential(0, 1, -100)(0.5);
    expect(expNegSmallDelta).toBeCloseTo(1 - Math.exp(-50), 12);
    const expNegCancel = exponential(-1e308, 0, -1500)(0.5);
    expect(Number.isFinite(expNegCancel)).toBe(true);
    expect(expNegCancel).toBeLessThan(-1e-18);
    expect(expNegCancel).toBeGreaterThan(-2e-18);
    expect(exponential(1e308, 1e308, -1500)(0.5)).toBe(1e308);
    expect(exponential(-1e308, 1e308, -20)(0.5)).toBeGreaterThan(0.9999 * 1e308);

    // v4: linear returns exact endpoints and handles infinite start_t / end_t without NaN.
    expect(linear(1, 0, 1e308, 0)(1)).toBe(1e308);
    expect(linear(1, 0, 0, 1e308)(0)).toBe(1e308);
    expect(linear(Infinity, 0, 1, 5)(0.5)).toBe(5);
    expect(linear(1, -Infinity, 1, 5)(0.5)).toBe(1);
    expect(Number.isNaN(linear(Infinity, -Infinity, 1, 5)(0.5))).toBe(true);

    // v4: entry extra-key snapshot and Object.prototype setter isolation for sigma_tolerance / stepParameters.
    const evilEntry = { _target_: "BondLengthPotential", parameters: {}, sigma_tolerance: 10, bogus: 1 };
    Object.defineProperty(evilEntry, "parameters", {
      enumerable: true,
      get() {
        delete evilEntry.bogus;
        return {};
      },
    });
    expect(() => potentialSpecs({ potentials: [evilEntry] })).toThrow(/takes no bogus/);

    Object.defineProperty(Object.prototype, "sigma_tolerance", {
      configurable: true,
      set() {
        throw new Error("prototype setter sigma_tolerance invoked");
      },
    });
    Object.defineProperty(Object.prototype, "guidance_weight", {
      configurable: true,
      set() {
        throw new Error("prototype setter guidance_weight invoked");
      },
    });
    Object.defineProperty(Object.prototype, "resampling_weight", {
      configurable: true,
      set() {
        throw new Error("prototype setter resampling_weight invoked");
      },
    });
    Object.defineProperty(Object.prototype, "buffer", {
      configurable: true,
      set() {
        throw new Error("prototype setter buffer invoked");
      },
    });
    try {
      const specs = potentialSpecs({
        potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: { buffer: 2 } }],
      });
      expect(specs[0][2].sigma_tolerance).toBe(10);
      const prm = stepParameters(0.5, specs);
      expect(prm.guidance_weight).toEqual([0]);
      expect(prm.resampling_weight).toEqual([1]);
      expect(prm.buffer).toEqual([2]);
    } finally {
      delete Object.prototype.sigma_tolerance;
      delete Object.prototype.guidance_weight;
      delete Object.prototype.resampling_weight;
      delete Object.prototype.buffer;
    }
  });

  it("preserves single-rounding angle bounds, unrounded negative sigma rejection, dense array/specs checks, and extreme schedule accuracy", () => {
    // v5: geometryBounds keeps single-rounding radian conversion matching C++ steer.h while rejecting pre-scaling overflow and tiny negative sigma.
    const deg = 109.5000001;
    const [loDeg, hiDeg] = geometryBounds([deg, deg, 0.0], 10.0, true);
    expect(loDeg).toBe(Math.fround((deg * Math.PI) / 180));
    expect(hiDeg).toBe(Math.fround((deg * Math.PI) / 180));
    expect(() => geometryBounds([1.5, 1.5, -1e-50], 10.0)).toThrow(/sigma/);
    expect(() => geometryBounds([120, 120, -1e-50], 10.0, true)).toThrow(/sigma/);

    // v5: denseArray rejects getter-mutated array length and deduplicates PiecewiseStepFunction validation.
    const growPots = [];
    Object.defineProperty(growPots, 0, {
      enumerable: true,
      get() {
        growPots.push({ _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: {} });
        return { _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: {} };
      },
    });
    expect(() => potentialSpecs({ potentials: growPots })).toThrow(/length changed/);

    let threshReads = 0;
    const singleReadThresh = [];
    Object.defineProperty(singleReadThresh, 0, {
      enumerable: true,
      get() {
        threshReads += 1;
        return 0.5;
      },
    });
    potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 10,
        parameters: {
          guidance_weight: {
            _target_: "PiecewiseStepFunction",
            thresholds: singleReadThresh,
            values: [0.2, 0.0],
          },
        },
      }],
    });
    expect(threshReads).toBe(1);

    // v5: potentialSpecs rejects extra keys on schedules and getter-mutated parameter/schedule keys.
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 10,
        parameters: {
          guidance_weight: { _target_: "ExponentialInterpolation", start: 0, end: 1, alpha: 1, bogus: 2 },
        },
      }],
    })).toThrow(/takes no bogus/);

    const mutParams = {};
    Object.defineProperty(mutParams, "guidance_weight", {
      enumerable: true,
      get() {
        mutParams.buffer = 99;
        return 0.5;
      },
    });
    expect(() => potentialSpecs({
      potentials: [{ _target_: "BondLengthPotential", sigma_tolerance: 10, parameters: mutParams }],
    })).toThrow(/mutated/);

    // v5: stepParameters and guidanceInterval validate dense specs and prm.guidance_weight.
    expect(() => stepParameters(0.5, null)).toThrow(/specs/);
    expect(() => stepParameters(0.5, [, ])).toThrow(/must not be sparse/);
    expect(() => stepParameters(0.5, [["BondLengthPotential", null]])).toThrow(/mapping/);
    expect(() => guidanceInterval(0.5, null)).toThrow(/specs/);
    expect(() => guidanceInterval(0.5, [, ])).toThrow(/must not be sparse/);
    expect(() => guidanceInterval(0.5, [["BondLengthPotential", {}]], { guidance_weight: [] })).toThrow(/length/);
  });

  it("preserves schedule accuracy, reference parity, and extreme-span cancellation immunity", () => {
    // linear computes exact-rounded float64 linear interpolation (within 1 ULP of C++ steer.h on non-dyadic decimals) and avoids overflow/underflow/cancellation on extreme spans.
    const tNear = 1e308 - 2e292;
    expect(linear(1e308, -1e308, 0, 1e308)(tNear)).toBeCloseTo(0.5 * (1e308 - tNear), -280);
    expect(linear(0.75, 0.25, 1.0, 0.0)(0.375)).toBe(0.25);
    expect(Math.abs(linear(0.9, 0.1, 1.0, 0.0)(0.15) - (1.0 - ((1.0 - 0.0) * (0.9 - 0.15)) / (0.9 - 0.1)))).toBeLessThan(2e-16);
    expect(linear(1, -1, 1, -1)(0.1)).toBe(0.1);
    expect(linear(0.9, 0.1, 1.0, 0.0)(0.5)).toBe(1.0 - ((1.0 - 0.0) * (0.9 - 0.5)) / (0.9 - 0.1));
    expect(Math.abs(linear(1, -1, 1, -1)(1e-20) - 1e-20) / 1e-20).toBeLessThan(1e-12);
    expect(Math.abs(linear(3, -1, 3, -1)(1e-20) - 1e-20) / 1e-20).toBeLessThan(1e-12);
    const linTiny = linear(1e-308, -1e308, 0, 1e308)(0);
    expect(linTiny).toBeGreaterThan(0);
    expect(Math.abs(linTiny - 1e-308) / 1e-308).toBeLessThan(1e-12);
    expect(linear(1, 0, Infinity, 0)(0.5)).toBe(Infinity);
    expect(Number.isFinite(linear(1e308, -1e308, 1e308, -1e308)(1e-308))).toBe(true);
    expect(Math.abs(linear(1e308, -1e308, 1e308, -1e308)(1e-308) - 1e-308) / 1e-308).toBeLessThan(1e-12);
    // Extreme-span opposite-sign cancellation (previously lost precision when rawProd/aTerm overflowed).
    const linCancel200 = linear(1e200, -1e200, 1e200, -1e200)(1e188);
    expect(Math.abs(linCancel200 - 1e188) / 1e188).toBeLessThan(1e-12);
    const linCancel308 = linear(1e10, 0, 1e308, -1e308)(5e9 + 1);
    expect(Math.abs(linCancel308 - 2e298) / 2e298).toBeLessThan(1e-12);
    expect(linear(3e-323, 1e-323, 1e-308, 3e-308)(2e-323)).toBe(2e-308);
    expect(linear(1, 0, 1e17, 1)(0)).toBe(1);
    expect(linear(1, -Infinity, Infinity, 5)(0)).toBe(Infinity);
    expect(Number.isNaN(linear(1, -Infinity, 5, Infinity)(0))).toBe(true);
    expect(Number.isNaN(linear(Infinity, 0, Infinity, 5)(1))).toBe(true);
    expect(linear(Infinity, 0, 5, -Infinity)(0.5)).toBe(-Infinity);
    expect(Number.isNaN(linear(Infinity, 0, Infinity, 5)(0.5))).toBe(true);
    const linUnder = linear(1e-200, 0, 1e-200, 0)(5e-201);
    expect(Math.abs(linUnder - 5e-201) / 5e-201).toBeLessThan(1e-12);
    expect(Object.is(linear(49, 0, 1, -48)(48), 0)).toBe(true);
    expect(linear(1, 0, 1e17, 1)(1e-16)).toBeCloseTo(11, 10);
    expect(linear(1, 0, 1e17, -1)(5e-18)).toBeCloseTo(-0.5, 12);
    expect(Number.isNaN(linear(1, 0, "1", "5")(0.5))).toBe(true);
    expect(Number.isNaN(linear(1, 0, null, 5)(0.5))).toBe(true);

    // exponential avoids cancellation near t=1, for large negative alpha, tiny/subnormal alpha, and mid-small |alpha|.
    expect(exponential(0, 1, 1000)(1 - 1e-12)).toBeCloseTo(Math.exp(-1e-9), 12);
    expect(exponential(0, 1e308, 1e-10)(1e-315)).toBeCloseTo(1e-7, 12);
    expect(exponential(0, 1e308, -1e-7)(1e-315)).toBeCloseTo(1e-7, 12);
    expect(exponential(1, 5, Infinity)(0.5)).toBe(1);
    expect(exponential(1, 5, -Infinity)(0.5)).toBe(5);
    const expRef = 1 - Math.exp(-1);
    expect(exponential(0, 1, -1e16)(1e-16)).toBeCloseTo(expRef, 12);
    expect(exponential(0, 1, -1e20)(1e-20)).toBeCloseTo(expRef, 12);
    expect(exponential(0, 1, -1e20)(0.7e-20)).toBeGreaterThan(exponential(0, 1, -1e20)(0.5e-20));
    expect(exponential(0, 1, -1e308)(1e-300)).toBe(1);
    expect(exponential(0, Infinity, 1500)(0.5)).toBe(Infinity);
    expect(Number.isNaN(exponential(Infinity, -Infinity, 1500)(0.5))).toBe(true);
    expect(exponential(0, Infinity, -1e-7)(1e-320)).toBe(Infinity);
    expect(Number.isNaN(exponential(5, Infinity, Infinity)(0.5))).toBe(true);
    expect(exponential(Infinity, 5, Infinity)(0.5)).toBe(Infinity);
    expect(Number.isNaN(exponential(Infinity, 5, -Infinity)(0.5))).toBe(true);
    expect(exponential(5, Infinity, -Infinity)(0.5)).toBe(Infinity);
    expect(Number.isNaN(exponential("1", "5", 0)(0.5))).toBe(true);
    expect(Number.isNaN(exponential(undefined, 5, 0)(0))).toBe(true);
    expect(exponential(6, 1, 0)(0.75)).toBe(2.25);
    expect(exponential(6, 1, 0)(0.8)).toBe(2 - 2 ** -52);
    expect(exponential(0, 12, 4.795790545596741)(0.5)).toBe(1);
    const expTight = exponential(1, 0.0002, -40)(1 - 2 ** -53);
    expect(expTight >= 0.0002 && expTight <= 1).toBe(true);
    for (const alpha of [1e-10, 1e-8, -1e-8, 1e-7, 1e-4, 1e-3, -1e-3, 1e-2]) {
      // Exact analytic value of exponential(1, -1, alpha)(0.5) is tanh(alpha / 4).
      const got = exponential(1, -1, alpha)(0.5);
      const exact = Math.tanh(alpha / 4);
      expect(Math.abs(got - exact) / Math.abs(exact)).toBeLessThan(1e-12);
    }
    const expBigOpp = exponential(1e308, -1e308, 1e-7)(0.5);
    const expBigOppExact = 1e308 * Math.tanh(1e-7 / 4);
    expect(Math.abs(expBigOpp - expBigOppExact) / Math.abs(expBigOppExact)).toBeLessThan(1e-12);
    const expSub1 = exponential(1e308, -1e308, 1e-320)(0.5);
    const expSub1Ref = 0.25 * 1e308 * 1e-320;
    expect(Math.abs(expSub1 - expSub1Ref) / expSub1Ref).toBeLessThan(1e-12);
    const expSubMin = exponential(1e308, -1e308, Number.MIN_VALUE)(0.5);
    const expSubMinRef = 0.25 * 1e308 * Number.MIN_VALUE;
    expect(Math.abs(expSubMin - expSubMinRef) / expSubMinRef).toBeLessThan(1e-12);
  });

  it("rejects hostile getters, key mutations, invalid array lengths, and unprintable values", () => {
    // guidanceInterval reads prm.guidance_weight only once.
    let gwReads = 0;
    const hostilePrm = {};
    Object.defineProperty(hostilePrm, "guidance_weight", {
      enumerable: true,
      get() {
        gwReads += 1;
        return gwReads === 1 ? [0] : null;
      },
    });
    expect(guidanceInterval(0.5, [["BondLengthPotential", { guidance_interval: 3 }]], hostilePrm)).toEqual([0]);
    expect(gwReads).toBe(1);

    // schedule key mutation during _target_ read and parameter deletion during iteration are rejected.
    const mutSched = { start: 1, end: 2, alpha: 0 };
    Object.defineProperty(mutSched, "_target_", {
      enumerable: true,
      get() {
        delete mutSched.end;
        return "ExponentialInterpolation";
      },
    });
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 5,
        parameters: { guidance_weight: mutSched },
      }],
    })).toThrow(/mutated/);
    const mutParamsDel = { guidance_weight: 1 };
    Object.defineProperty(mutParamsDel, "resampling_weight", {
      enumerable: true,
      configurable: true,
      get() {
        delete mutParamsDel.guidance_weight;
        return 1;
      },
    });
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 5,
        parameters: mutParamsDel,
      }],
    })).toThrow(/removed|mutated/);

    // scheduleKeys check catches extra key deleted inside _target_ getter, and post-schedule key mutation.
    const hideExtraSched = { start: 0, end: 1, alpha: 0, extra: 42 };
    Object.defineProperty(hideExtraSched, "_target_", {
      enumerable: true,
      get() {
        delete hideExtraSched.extra;
        return "ExponentialInterpolation";
      },
    });
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 5,
        parameters: { guidance_weight: hideExtraSched },
      }],
    })).toThrow(/takes no extra/);

    const addAfterSched = { _target_: "ExponentialInterpolation", start: 0, end: 1 };
    Object.defineProperty(addAfterSched, "alpha", {
      enumerable: true,
      get() {
        addAfterSched.injected = 1;
        return 0;
      },
    });
    expect(() => potentialSpecs({
      potentials: [{
        _target_: "BondLengthPotential",
        sigma_tolerance: 5,
        parameters: { guidance_weight: addAfterSched },
      }],
    })).toThrow(/mutated/);

    // denseArray rejects Proxies whose length trap returns invalid values (NaN, negative, non-integer, > 2^32 - 1).
    for (const badLen of [NaN, -1, 1.5, 0x100000000, "2"]) {
      const badLenArr = new Proxy([], {
        get(target, prop, receiver) {
          if (prop === "length") return badLen;
          return Reflect.get(target, prop, receiver);
        },
      });
      expect(() => piecewise(badLenArr, [1])).toThrow(/valid length/);
    }

    // guidanceInterval rejects <= 0 unconditionally (matching C++ steer.h).
    const negZeroSpec = [["SymmetricChainCOMPotential", { guidance_interval: -0.5, guidance_weight: 0.5 }, {}]];
    expect(() => guidanceInterval(0.5, negZeroSpec)).toThrow(/invalid guidance_interval/);
    expect(() => guidanceInterval(0.5, [["SymmetricChainCOMPotential", { guidance_interval: -0, guidance_weight: 0.5 }, {}]])).toThrow(/invalid guidance_interval/);

    // Hostile function / toStringTag in fmtVal must not crash error formatting (including hostile t and step).
    const badFn = () => 1;
    badFn.toString = () => { throw new Error("boom fn"); };
    const badTag = {
      toString() { throw new Error("boom toString"); },
      valueOf() { throw new Error("boom valueOf"); },
      get [Symbol.toStringTag]() { throw new Error("boom tag"); },
    };
    expect(() => guidanceInterval(
      badTag,
      [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: () => badFn }, {}]],
      { guidance_weight: [1] },
      badTag,
    )).toThrow(/^Error: ChiralAtomPotential: invalid guidance_interval \[object Function\] at step <object> \(t=<object>\)$/);
    expect(() => guidanceInterval(0.5, [["ChiralAtomPotential", { buffer: 0.5, guidance_interval: badTag }, {}]])).toThrow(/^Error: ChiralAtomPotential: invalid guidance_interval <object> \(t=0\.5\)$/);

    // clonePlainMapping rejects getters that delete or add keys during snapshot (even when Object.prototype shadows it).
    const deletingParams = {};
    Object.defineProperty(deletingParams, "guidance_weight", {
      enumerable: true,
      configurable: true,
      get() { delete deletingParams.buffer; return 0.1; },
    });
    deletingParams.buffer = 0.5;
    expect(() => stepParameters(0.5, [["ChiralAtomPotential", deletingParams, {}]])).toThrow(/mutated during snapshot/);
    const addingParams = {};
    Object.defineProperty(addingParams, "guidance_weight", {
      enumerable: true,
      configurable: true,
      get() { addingParams.resampling_weight = 2.0; return 0.1; },
    });
    expect(() => stepParameters(0.5, [["ChiralAtomPotential", addingParams, {}]])).toThrow(/mutated during snapshot/);
    Object.defineProperty(Object.prototype, "guidance_weight", {
      configurable: true,
      value: 999,
    });
    try {
      const delParams = {};
      Object.defineProperty(delParams, "buffer", {
        enumerable: true,
        configurable: true,
        get() { delete delParams.guidance_weight; return 0.5; },
      });
      Object.defineProperty(delParams, "guidance_weight", {
        enumerable: true,
        configurable: true,
        value: 0.1,
      });
      expect(() => stepParameters(0.5, [["ChiralAtomPotential", delParams, {}]])).toThrow(/mutated during snapshot/);
    } finally {
      delete Object.prototype.guidance_weight;
    }
  });

  it("validates and single-read snapshots hostTables refs, planar_bond_index, chain_sizes, and symmetric_chain_index", () => {
    // hostTables snapshots and validates own sigma_tolerance even on empty bond_ref/angle_ref, and geometryBounds accepts typed arrays & normalizes -0.
    const emptyRefs = { ...minimalTables(), bond_ref: [], angle_ref: [] };
    expect(() => hostTables(emptyRefs, [["BondLengthPotential", {}, { sigma_tolerance: -1 }]])).toThrow(/sigma_tolerance/);
    expect(() => hostTables(emptyRefs, [["BondAnglePotential", {}, {}]])).toThrow(/sigma_tolerance/);
    let tolReads = 0;
    const singleReadArgs = {};
    Object.defineProperty(singleReadArgs, "sigma_tolerance", {
      enumerable: true,
      get() {
        tolReads += 1;
        return tolReads === 1 ? 10 : -5;
      },
    });
    hostTables(minimalTables(), [["BondLengthPotential", {}, singleReadArgs]]);
    expect(tolReads).toBe(1);
    const taBounds = geometryBounds(new Float32Array([1.5, 1.5, 0.02]), 10.0);
    expect(taBounds.length).toBe(2);
    expect(taBounds[0]).toBeCloseTo(1.3, 5);
    expect(taBounds[1]).toBeCloseTo(1.7, 5);
    const zeroBounds = geometryBounds([-0, -0, 0], 0);
    expect(Object.is(zeroBounds[0], 0)).toBe(true);
    expect(Object.is(zeroBounds[1], 0)).toBe(true);

    let bondRefReads = 0;
    const singleReadTables = { ...minimalTables() };
    delete singleReadTables.bond_ref;
    Object.defineProperty(singleReadTables, "bond_ref", {
      enumerable: true,
      configurable: true,
      get() {
        bondRefReads += 1;
        if (bondRefReads > 1) throw new Error("bond_ref getter read twice");
        return [[1.5, 1.5, 0.02]];
      },
    });
    const htOnce = hostTables(singleReadTables, [
      ["BondLengthPotential", {}, { sigma_tolerance: 10 }],
      ["BondLengthPotential", {}, { sigma_tolerance: 5 }],
    ]);
    expect(bondRefReads).toBe(1);
    expect(htOnce["bond_lower.0"].length).toBe(1);
    expect(htOnce["bond_lower.0"][0]).toBeCloseTo(1.3, 5);
    expect(htOnce["bond_lower.1"][0]).toBeCloseTo(1.4, 5);

    const sparseRefTables = { ...minimalTables(), bond_ref: [, ] };
    expect(() => hostTables(sparseRefTables, [["BondLengthPotential", {}, { sigma_tolerance: 10 }]])).toThrow(/sparse/);

    Object.defineProperty(Object.prototype, "bond_lower.0", {
      configurable: true,
      set() { throw new Error("prototype setter bond_lower.0 invoked"); },
    });
    Object.defineProperty(Object.prototype, "planar_improper_index", {
      configurable: true,
      set() { throw new Error("prototype setter planar_improper_index invoked"); },
    });
    Object.defineProperty(Object.prototype, "symmetric_chain_pairs", {
      configurable: true,
      set() { throw new Error("prototype setter symmetric_chain_pairs invoked"); },
    });
    Object.defineProperty(Object.prototype, "bond_ref", {
      configurable: true,
      value: [[1.5, 1.5, 0.02]],
    });
    try {
      const htProto = hostTables(minimalTables(), [["BondLengthPotential", {}, { sigma_tolerance: 10 }]]);
      expect(Object.hasOwn(htProto, "bond_lower.0")).toBe(true);
      expect(Object.hasOwn(htProto, "planar_improper_index")).toBe(true);
      expect(Object.hasOwn(htProto, "symmetric_chain_pairs")).toBe(true);
      expect(htProto["bond_lower.0"][0]).toBeCloseTo(1.3, 5);
      const missingOwnRef = { ...minimalTables() };
      delete missingOwnRef.bond_ref;
      expect(() => hostTables(missingOwnRef, [["BondLengthPotential", {}, { sigma_tolerance: 10 }]])).toThrow(/bond_ref/);
    } finally {
      delete Object.prototype["bond_lower.0"];
      delete Object.prototype.planar_improper_index;
      delete Object.prototype.symmetric_chain_pairs;
      delete Object.prototype.bond_ref;
    }

    // hostTables rejects non-mapping tables, malformed planar_bond_index / symmetric_chain_index / chain_sizes, and guards Object.prototype[0]/[1].
    expect(() => hostTables(null)).toThrow(/tables must be a mapping/);
    expect(() => hostTables([])).toThrow(/tables must be a mapping/);
    Object.defineProperty(Object.prototype, 0, {
      configurable: true,
      get() { throw new Error("prototype index 0 accessed"); },
    });
    Object.defineProperty(Object.prototype, 1, {
      configurable: true,
      get() { throw new Error("prototype index 1 accessed"); },
    });
    try {
      const htEmptySym = hostTables({ ...minimalTables(), symmetric_chain_index: [] }, [["BondLengthPotential", {}, { sigma_tolerance: 10 }]]);
      expect(htEmptySym.symmetric_chain_pairs[0].length).toBe(0);
      const sparsePlanar = new Array(6);
      expect(() => hostTables({ ...minimalTables(), planar_bond_index: sparsePlanar }, [["BondLengthPotential", {}, { sigma_tolerance: 10 }]])).toThrow(/sparse/);
      const partialSym = [new Int32Array([0])];
      expect(() => hostTables({ ...minimalTables(), symmetric_chain_index: partialSym }, [["BondLengthPotential", {}, { sigma_tolerance: 10 }]])).toThrow(/empty or have 2 rows/);
    } finally {
      delete Object.prototype[0];
      delete Object.prototype[1];
    }

    // Malformed planar_bond_index, symmetric_chain_index, and chain_sizes are rejected loudly.
    expect(() => hostTables({ ...minimalTables(), planar_bond_index: "bad" }, [])).toThrow(/planar_bond_index must be an array/);
    expect(() => hostTables({ ...minimalTables(), planar_bond_index: [[0], [1], [2]] }, [])).toThrow(/empty or have 6 rows/);
    expect(() => hostTables({
      ...minimalTables(),
      planar_bond_index: [[0, 1], [0], [0, 1], [0, 1], [0, 1], [0, 1]],
    }, [])).toThrow(/equal length/);
    expect(() => hostTables({
      ...minimalTables(),
      planar_bond_index: [[1.5], [0], [0], [0], [0], [0]],
    }, [])).toThrow(/int32/);
    expect(() => hostTables({ ...minimalTables(), symmetric_chain_index: "bad" }, [])).toThrow(/symmetric_chain_index must be an array/);
    expect(() => hostTables({
      ...minimalTables(),
      chain_sizes: [2, 2],
      symmetric_chain_index: [[0, 1], [1]],
    }, [])).toThrow(/equal length/);
    expect(() => hostTables({
      ...minimalTables(),
      chain_sizes: [2, 2],
      symmetric_chain_index: [[0], [5]],
    }, [])).toThrow(/out-of-bounds/);
    expect(() => hostTables({
      ...minimalTables(),
      chain_sizes: [2, 2],
      symmetric_chain_index: [[-1], [0]],
    }, [])).toThrow(/out-of-bounds/);
    expect(() => hostTables({
      ...minimalTables(),
      chain_sizes: [2, -1],
    }, [])).toThrow(/nonnegative/);
    expect(() => hostTables({
      ...minimalTables(),
      chain_sizes: "bad",
    }, [])).toThrow(/chain_sizes/);

    // hostTables snapshots symmetric_chain_index[0]/[1], planar_bond_index[0], and ref rows once.
    let sym0Reads = 0;
    let sym1Reads = 0;
    let planar0Reads = 0;
    const oneShotSym = [];
    Object.defineProperty(oneShotSym, 0, { enumerable: true, configurable: true, get() { sym0Reads += 1; return new Int32Array([0, 1]); } });
    Object.defineProperty(oneShotSym, 1, { enumerable: true, configurable: true, get() { sym1Reads += 1; return new Int32Array([1, 0]); } });
    const oneShotPlanar = [];
    Object.defineProperty(oneShotPlanar, 0, { enumerable: true, configurable: true, get() { planar0Reads += 1; return new Int32Array([0]); } });
    for (let r = 1; r < 6; r += 1) oneShotPlanar[r] = new Int32Array([r]);
    const htOneShot = hostTables(
      { ...minimalTables(), atom_pad_mask: new Uint8Array(6).fill(1), chain_sizes: [2, 2], symmetric_chain_index: oneShotSym, planar_bond_index: oneShotPlanar },
      [["BondLengthPotential", {}, { sigma_tolerance: 10 }]],
    );
    expect(sym0Reads).toBe(1);
    expect(sym1Reads).toBe(1);
    expect(planar0Reads).toBe(1);
    expect(Array.from(htOneShot.symmetric_chain_pairs[0])).toEqual([0, 1]);

    const row1 = [1.4, 1.4, 0.01];
    let reads = 0;
    const mutatingRow = [];
    Object.defineProperty(mutatingRow, 0, { enumerable: true, configurable: true, get() { reads += 1; return reads === 1 ? 1.5 : 99.0; } });
    Object.defineProperty(mutatingRow, 1, { enumerable: true, configurable: true, value: 1.5 });
    Object.defineProperty(mutatingRow, 2, { enumerable: true, configurable: true, value: 0.02 });
    const mutRefTables = { ...minimalTables(), bond_ref: [mutatingRow, row1] };
    const htTwoBond = hostTables(mutRefTables, [
      ["BondLengthPotential", {}, { sigma_tolerance: 10 }],
      ["BondLengthPotential", {}, { sigma_tolerance: 5 }],
    ]);
    expect(reads).toBe(1);
    expect(htTwoBond["bond_lower.0"][0]).toBeCloseTo(1.3, 5);
    expect(htTwoBond["bond_lower.1"][0]).toBeCloseTo(1.4, 5);
  });

  it("snapshots specs (including inner param mappings) across async denoise in steeredSample and fkcSample", async () => {
    const refSpecs = [["BondLengthPotential", { guidance_weight: 0.1, resampling_weight: 1.0, guidance_interval: 1 }, { sigma_tolerance: 10 }]];
    const tables = hostTables(minimalTables(), refSpecs);
    const refOut = await steeredSample({
      denoise: async (noisy) => noisy.map((v) => Float64Array.from(v)),
      tables,
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      align: (x) => Float64Array.from(x),
      numSteps: 3,
      resamplingInterval: 1,
      numGdSteps: 1,
      specs: refSpecs,
    });

    const mutParams = { guidance_weight: 0.1, resampling_weight: 1.0, guidance_interval: 1 };
    const mutSpecs = [["BondLengthPotential", mutParams, { sigma_tolerance: 10 }]];
    const out = await steeredSample({
      denoise: async (noisy) => {
        mutParams.guidance_interval = NaN;
        mutParams.guidance_weight = NaN;
        mutParams.resampling_weight = NaN;
        mutSpecs[0] = ["BogusPotential", {}, {}];
        return noisy.map((v) => Float64Array.from(v));
      },
      tables,
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      align: (x) => Float64Array.from(x),
      numSteps: 3,
      resamplingInterval: 1,
      numGdSteps: 1,
      specs: mutSpecs,
    });
    expect(out.length).toBe(1);
    expect(Array.from(out[0])).toEqual(Array.from(refOut[0]));

    const refFkc = await fkcSample({
      denoiseWithGrad: async (reheated) => ({
        den: reheated.map((v) => Float64Array.from(v)),
        gx: reheated.map((v) => new Float64Array(v.length)),
        gs: new Float64Array(reheated.length),
        u: 0,
      }),
      tables,
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      numSteps: 3,
      specs: refSpecs,
    });

    const mutFkcParams = { guidance_weight: 0.1, resampling_weight: 1.0, guidance_interval: 1 };
    const mutFkcSpecs = [["BondLengthPotential", mutFkcParams, { sigma_tolerance: 10 }]];
    const outFkc = await fkcSample({
      denoiseWithGrad: async (reheated) => {
        mutFkcParams.guidance_interval = NaN;
        mutFkcParams.guidance_weight = NaN;
        mutFkcParams.resampling_weight = NaN;
        mutFkcSpecs[0] = ["BogusPotential", {}, {}];
        return {
          den: reheated.map((v) => Float64Array.from(v)),
          gx: reheated.map((v) => new Float64Array(v.length)),
          gs: new Float64Array(reheated.length),
          u: 0,
        };
      },
      tables,
      mask: new Uint8Array([1, 1]),
      particles: 1,
      draws: minimalDraws(),
      numSteps: 3,
      specs: mutFkcSpecs,
    });
    expect(outFkc.x.length).toBe(1);
    expect(outFkc.nonFiniteStep).toBe(-1);
    expect(Array.from(outFkc.x[0])).toEqual(Array.from(refFkc.x[0]));
  });

  it("handles v13 exact linear/exponential cancellation, getter guards, TypedArray hardening, and hostTables chain_sizes", async () => {
    const vm = await import("node:vm");

    // 1. linear() exact BigInt rational evaluation avoids cancellation across extreme exponents and small-gap windows.
    expect(linear(1.1, -1.1, 1.3, -1.3)(1e-40)).toBeCloseTo(1.1818181818181816e-40, 50);
    expect(linear(1.3, -1.3, Number.MAX_VALUE, -Number.MAX_VALUE)(1e-40)).toBeGreaterThan(0);
    expect(linear(1.3, -1.3, 1.7, -1.7)(1e-35)).toBeCloseTo(1.3076923076923075e-35, 45);
    expect(linear(1.3, -1.3, 1e308, -1e308)(1e-100)).toBeGreaterThan(7.6e207);
    expect(linear(1, 1e-50, 1, -1e-50)(2e-50)).toBeCloseTo(2e-100, 110);
    // Monotonicity across t=1e-40 -> 0 -> -1e-40.
    const linSym = linear(1.1, -1.1, 1.3, -1.3);
    expect(linSym(1e-40)).toBeGreaterThan(linSym(0));
    expect(linSym(0)).toBe(0);
    expect(linSym(-1e-40)).toBeLessThan(linSym(0));

    // 2. exponential() opposite-sign cancellation for small s < 1e-300, tiny |a|, and alpha === 0.
    const eNegLargeA = exponential(1, -1e308, -100)(1e-310);
    expect(Number.isFinite(eNegLargeA)).toBe(true);
    expect(eNegLargeA).toBeGreaterThan(0);
    expect(eNegLargeA).toBeLessThan(1e-10);
    const eTinyA = exponential(1, -(2 ** 1020), 1e-100)(2 ** -1020);
    expect(eTinyA).toBeGreaterThan(0);
    expect(eTinyA).toBeLessThan(1e-90);
    const eTinyA2 = exponential(1, -(2 ** 200), 1e-100)(2 ** -200);
    expect(eTinyA2).toBeLessThan(0);
    expect(eTinyA2).toBeGreaterThan(-1e-50);
    const eZeroA = exponential(1, -(2 ** 1023), 0)(2 ** -1023);
    expect(eZeroA).toBeLessThan(0);
    expect(eZeroA).toBeGreaterThan(-1e-300);

    // 3. potentialSpecs rejects _target_ getter deleting parameters or mutating entry keys.
    const delParamEntry = { parameters: { buffer: 0.5 } };
    Object.defineProperty(delParamEntry, "_target_", {
      enumerable: true,
      configurable: true,
      get() {
        delete delParamEntry.parameters;
        return "ChiralAtomPotential";
      },
    });
    expect(() => potentialSpecs({ potentials: [delParamEntry] })).toThrow(/mutated during validation/);

    // 4. hostTables snapshots spec tuples densely before checking length < 2 (no double getter read).
    let tupleReads = 0;
    const shrinkTuple = [];
    Object.defineProperty(shrinkTuple, 0, {
      enumerable: true,
      configurable: true,
      get() {
        tupleReads += 1;
        shrinkTuple.length = 1;
        return "BondLengthPotential";
      },
    });
    shrinkTuple[1] = {};
    shrinkTuple[2] = { sigma_tolerance: 10 };
    expect(() => hostTables(minimalTables(), [shrinkTuple])).toThrow(/sparse|mutated|tuple/);
    expect(tupleReads).toBe(1);

    // 5. Intrinsic TypedArray checks reject cross-realm DataView, subclass length spoofing, and detached buffers.
    const xrDv = vm.runInNewContext("new DataView(new ArrayBuffer(12))");
    expect(() => geometryBounds(xrDv, 10)).toThrow(/3-element array/);
    expect(() => hostTables({ ...minimalTables(), chain_sizes: xrDv }, [])).toThrow(/array or typed array/);

    class SpoofI32 extends Int32Array {
      get length() { return 0; }
    }
    const spoofedSizes = new SpoofI32([2, -1]);
    expect(() => hostTables({ ...minimalTables(), chain_sizes: spoofedSizes }, [])).toThrow(/nonnegative/);
    class SpoofF64 extends Float64Array {
      get length() { return 3; }
    }
    const spoofedRef = new SpoofF64([1.5, 1.5]);
    expect(() => geometryBounds(spoofedRef, 10)).toThrow(/3-element array/);

    const detBuf = new ArrayBuffer(12);
    const detF32 = new Float32Array(detBuf);
    const detI32 = new Int32Array(detBuf);
    detBuf.transfer();
    expect(() => geometryBounds(detF32, 10)).toThrow(/3-element array/);
    expect(() => hostTables({ ...minimalTables(), chain_sizes: detI32 }, [])).toThrow(/detached/);

    // 6. hostTables stores snapshotted chain_sizes on returned object so later caller mutation cannot affect it.
    const callerChainSizes = [2, 3];
    const htSnap = hostTables({ ...minimalTables(), chain_sizes: callerChainSizes }, []);
    callerChainSizes[0] = -999;
    expect(htSnap.chain_sizes instanceof Int32Array).toBe(true);
    expect(Array.from(htSnap.chain_sizes)).toEqual([2, 3]);
  });

  it("handles v14 exact oppSign exponential cancellation, intrinsic detached checks, planar bounds, and enumerability alignment", () => {
    // 1. Intrinsic ArrayBuffer.prototype.detached getter: spoofed own `detached: true` does not fool typedArrayMeta, and SharedArrayBuffer works.
    const spoofBuf = new ArrayBuffer(12);
    Object.defineProperty(spoofBuf, "detached", { value: true, configurable: true });
    const spoofF32 = new Float32Array(spoofBuf);
    spoofF32.set([1.5, 1.5, 0.02]);
    const [bLo, bHi] = geometryBounds(spoofF32, 10);
    expect(bLo).toBeCloseTo(1.3, 5);
    expect(bHi).toBeCloseTo(1.7, 5);

    if (typeof SharedArrayBuffer !== "undefined") {
      const sab = new SharedArrayBuffer(12);
      const sabF32 = new Float32Array(sab);
      sabF32.set([1.5, 1.5, 0.02]);
      const [sLo, sHi] = geometryBounds(sabF32, 10);
      expect(sLo).toBeCloseTo(1.3, 5);
      expect(sHi).toBeCloseTo(1.7, 5);
      const sabI32 = new Int32Array(new SharedArrayBuffer(8));
      sabI32.set([2, 3]);
      const htSab = hostTables({ ...minimalTables(), chain_sizes: sabI32 }, []);
      expect(Array.from(htSab.chain_sizes)).toEqual([2, 3]);
    }

    // 2. Exact opposite-sign exponential cancellation across tiny |alpha| (2nd/3rd-order) and |alpha| >= 1e-2 zero crossings.
    expect(exponential(1.0, -(2 ** 332), 2 ** -331)(2 ** -332)).toBe(-4.354733922100868e-201);
    expect(exponential(1.0, -(2 ** 332), -(2 ** -331))(2 ** -332)).toBe(-2.28597478256455e-100);
    expect(exponential(1.0, -1.0, 1e-3)(0.50025)).toBe(-0.000250000046874948);
    expect(exponential(1.0, -1.0, 1.0)(0.6201145069582775)).toBe(4.2591517505760415e-18);
    expect(exponential(1.0, -1e308, -100.0)(1e-310)).toBe(3.0440881860807904e-15);
    expect(exponential(1.0, -1e308, 1e100)(1.0 - 1e-12)).toBe(1.0);
    expect(exponential(1.0, -1e308, 1e100)(1.0 - 2 ** -53)).toBe(1.0);

    // Guard Object.prototype[0] setter during exact exponential evaluation.
    Object.defineProperty(Object.prototype, 0, {
      configurable: true,
      set() { throw new Error("Object.prototype[0] setter invoked"); },
    });
    try {
      expect(exponential(1.0, -(2 ** 332), 2 ** -331)(2 ** -332)).toBe(-4.354733922100868e-201);
      expect(exponential(1.0, -1e308, -100.0)(1e-310)).toBe(3.0440881860807904e-15);
    } finally {
      delete Object.prototype[0];
    }

    // 2b. v15 exact exponential cancellation for |alpha| > 365 (no 1 - tiny truncation) and subnormal zero-endpoint ties.
    expect(exponential(1.0, -1e308, -500.0)(2e-311)).toBe(5.2450652770205445e-14);
    expect(exponential(1.0, -1e308, -1000.0)(1e-311)).toBe(5.2450652770205445e-14);
    expect(exponential(1.0, -1e308, -400.0)(2.5e-311)).toBe(-4.6362476398043865e-14);
    expect(exponential(-1.0, 2 ** 600, 500.0)(1.0 - (600.0 * Math.LN2) / 500.0)).toBe(2.812050636826236e-15);
    expect(exponential(0.0, Number.MIN_VALUE, -1e-20)(0.5)).toBe(Number.MIN_VALUE);
    expect(exponential(0.0, Number.MIN_VALUE, 1e-20)(0.5)).toBe(0);
    expect(exponential(Number.MIN_VALUE, 0.0, 1e-20)(0.5)).toBe(Number.MIN_VALUE);
    expect(exponential(0.0, 1e308, 0.5)(Number.MIN_VALUE)).toBe(3.8079963472450153e-16);
    expect(exponential(0.0, 1e308, -100.0)(Number.MIN_VALUE)).toBe(4.9406564584124655e-14);

    // 3. hostTables validates & snapshots atom_pad_mask, rejects OOB resizable views, and checks planar_bond_index bounds.
    expect(() => hostTables({
      ...minimalTables(),
      atom_pad_mask: new Uint8Array(6).fill(1),
      planar_bond_index: [[-1], [0], [1], [2], [3], [4]],
    }, [])).toThrow(/planar_bond_index.*out-of-bounds/);
    expect(() => hostTables({
      ...minimalTables(),
      atom_pad_mask: new Uint8Array(4).fill(1),
      planar_bond_index: [[0], [1], [2], [3], [4], [0]],
    }, [])).toThrow(/planar_bond_index.*out-of-bounds/);
    expect(() => hostTables({ ...minimalTables(), atom_pad_mask: 5 }, [])).toThrow(/atom_pad_mask must be an array or typed array/);
    expect(() => hostTables({ ...minimalTables(), atom_pad_mask: null }, [])).toThrow(/atom_pad_mask must be an array or typed array/);
    expect(() => hostTables({ ...minimalTables(), atom_pad_mask: { length: 10 } }, [])).toThrow(/atom_pad_mask must be an array or typed array/);
    const sparseMask = [1, , 1];
    expect(() => hostTables({ ...minimalTables(), atom_pad_mask: sparseMask }, [])).toThrow(/sparse/);
    const callerMask = new Uint8Array([1, 1, 1, 1, 1, 1]);
    const htMaskSnap = hostTables({
      ...minimalTables(),
      atom_pad_mask: callerMask,
      planar_bond_index: [[0], [1], [2], [3], [4], [5]],
    }, []);
    callerMask[0] = 0;
    expect(htMaskSnap.atom_pad_mask[0]).toBe(1);
    expect(htMaskSnap.atom_pad_mask.length).toBe(6);

    if (typeof ArrayBuffer.prototype.resize === "function") {
      const rab1 = new ArrayBuffer(16, { maxByteLength: 32 });
      const oobSizes = new Int32Array(rab1, 0, 4);
      rab1.resize(4);
      expect(() => hostTables({ ...minimalTables(), chain_sizes: oobSizes }, [])).toThrow(/detached|out-of-bounds/);

      const rab2 = new ArrayBuffer(16, { maxByteLength: 32 });
      const oobMask = new Uint8Array(rab2, 4, 8);
      rab2.resize(2);
      expect(() => hostTables({ ...minimalTables(), atom_pad_mask: oobMask }, [])).toThrow(/detached|out-of-bounds/);

      const rab3 = new ArrayBuffer(16, { maxByteLength: 32 });
      const oobRef = new Float32Array(rab3, 0, 3);
      rab3.resize(4);
      expect(() => geometryBounds(oobRef, 10)).toThrow(/3-element array/);

      const rabZero = new ArrayBuffer(16, { maxByteLength: 32 });
      const validZero = new Int32Array(rabZero, 0, 0);
      rabZero.resize(4);
      const htValidZero = hostTables({ ...minimalTables(), chain_sizes: validZero }, []);
      expect(htValidZero.chain_sizes.length).toBe(0);
    }

    // 4. Enumerability alignment: non-enumerable own properties are ignored consistently with Object.keys.
    const nonEnumEntry = { parameters: { guidance_weight: 0.1 } };
    Object.defineProperty(nonEnumEntry, "_target_", {
      value: "bioemu.potentials.StereoBondPotential",
      enumerable: false,
      configurable: true,
    });
    expect(() => potentialSpecs({ potentials: [nonEnumEntry] })).toThrow(/without _target_/);

    const nonEnumTolEntry = {
      _target_: "bioemu.potentials.BondLengthPotential",
      parameters: { guidance_weight: 0.1 },
    };
    Object.defineProperty(nonEnumTolEntry, "sigma_tolerance", {
      value: 10,
      enumerable: false,
      configurable: true,
    });
    expect(() => potentialSpecs({ potentials: [nonEnumTolEntry] })).toThrow(/needs sigma_tolerance/);
  });
});
