import { describe, expect, it } from "./harness.js";
import { fkcSample, steeredSample } from "../shared/bioemu2/sampler.js";

// colabfold-cpp steer.h: "the particles must divide into resampling groups" - refused before any denoiser call,
// where a ragged last group read past the particles (groupedSoftmax, systematicResample) and weighed NaN.
describe("BioEmu2 steered samplers refuse particles that do not divide into resampling groups", () => {
  const never = () => { throw new Error("the denoiser was called"); };
  const refusal = async (run) => { try { await run(); return null; } catch (error) { return error.message; } };
  it("steeredSample", async () => {
    expect(await refusal(() => steeredSample({ denoise: never, particles: 5, groupSize: 2 })))
      .toBe("the particles must divide into resampling groups");
  });
  it("fkcSample", async () => {
    expect(await refusal(() => fkcSample({ denoiseWithGrad: never, particles: 3, groupSize: 2 })))
      .toBe("the particles must divide into resampling groups");
  });
});
