import { expect, it } from "vitest";
import {
  IDENTITY_ROLES,
  isIdentityRole,
} from "./identityRoles";

it("accepts every declared identity role and rejects unknown values", () => {
  for (const role of IDENTITY_ROLES) expect(isIdentityRole(role), role).toBe(true);
  expect(isIdentityRole("guest")).toBe(false);
  expect(isIdentityRole(null)).toBe(false);
});
