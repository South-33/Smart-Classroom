import { expect, it } from "vitest";
import {
  IDENTITY_ROLES,
  identityRoleGroupLabels,
  identityRoleLabels,
  isIdentityRole,
} from "./identityRoles";

it("keeps the shared identity role contract ordered and includes Staff", () => {
  expect(IDENTITY_ROLES).toEqual(["student", "teacher", "staff", "admin", "cleaner"]);
  expect(identityRoleLabels.staff).toBe("Staff");
  expect(identityRoleGroupLabels.staff).toBe("Staff");
  expect(isIdentityRole("staff")).toBe(true);
  expect(isIdentityRole("guest")).toBe(false);
});
