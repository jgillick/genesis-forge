import { expect, it } from "vitest";
import { formatTick, formatValue } from "./chartNumbers";

it("gives a tick enough digits to tell it from the next one", () => {
  expect(formatTick(0, 0.5)).toBe("0");
  expect(formatTick(1.5, 0.5)).toBe("1.5");
  expect(formatTick(200, 100)).toBe("200");
  expect(formatTick(1.01e-5, 1e-7)).toBe("1.01e-5");
});

it("writes very small and very large values with an exponent", () => {
  expect(formatValue(0.00012)).toBe("1.20e-4");
  expect(formatValue(2_500_000)).toBe("2.50e+6");
  expect(formatValue(0)).toBe("0");
});
