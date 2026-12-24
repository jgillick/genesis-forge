// Runs before each test file
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// jsdom has the <dialog> element, but not the methods that open and close it
HTMLDialogElement.prototype.showModal = function () {
  this.open = true;
};
HTMLDialogElement.prototype.close = function () {
  this.open = false;
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});
