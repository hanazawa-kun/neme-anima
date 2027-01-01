import { describe, expect, it } from "vitest";
import { basename, refImageUrl, frameThumbUrl } from "../src/lib/api";

describe("basename (Windows + POSIX paths)", () => {
  it("handles backslash paths stored by a Windows server", () => {
    expect(basename("C:\\Users\\me\\proj\\refs\\a b.png")).toBe("a b.png");
  });
  it("handles POSIX and mixed separators", () => {
    expect(basename("/home/me/refs/x.png")).toBe("x.png");
    expect(basename("C:/Users/me\\refs/x.png")).toBe("x.png");
  });
  it("tolerates trailing separators and bare names", () => {
    expect(basename("refs\\x.png")).toBe("x.png");
    expect(basename("x.png")).toBe("x.png");
  });
});

describe("image urls", () => {
  it("refImageUrl never leaks a path into the URL", () => {
    const u = refImageUrl("p", "C:\\a\\refs\\r 1.png", 96);
    expect(u).toBe("/api/projects/p/refs/r%201.png/image?size=96");
    expect(u).not.toContain("%5C");
  });
  it("frameThumbUrl carries the size", () => {
    expect(frameThumbUrl("p", "f_1", 256)).toBe("/api/projects/p/frames/f_1/thumb?size=256");
  });
});
