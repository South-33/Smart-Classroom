export const IDENTITY_ROLES = ["student", "teacher", "staff", "admin", "cleaner"] as const;

export type IdentityRole = (typeof IDENTITY_ROLES)[number];

export const identityRoleLabels: Record<IdentityRole, string> = {
  student: "Student",
  teacher: "Teacher",
  staff: "Staff",
  admin: "Admin",
  cleaner: "Cleaner",
};

export const identityRoleGroupLabels: Record<IdentityRole, string> = {
  student: "Students",
  teacher: "Teachers",
  staff: "Staff",
  admin: "Admins",
  cleaner: "Cleaners",
};

export function isIdentityRole(value: unknown): value is IdentityRole {
  return typeof value === "string" && (IDENTITY_ROLES as readonly string[]).includes(value);
}
