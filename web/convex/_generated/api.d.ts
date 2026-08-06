/* eslint-disable */
/**
 * Generated `api` utility.
 *
 * THIS CODE IS AUTOMATICALLY GENERATED.
 *
 * To regenerate, run `npx convex dev`.
 * @module
 */

import type * as enrollment from "../enrollment.js";
import type * as identitySync from "../identitySync.js";
import type * as r2 from "../r2.js";
import type * as r2Node from "../r2Node.js";
import type * as researchEnrollment from "../researchEnrollment.js";
import type * as researchR2 from "../researchR2.js";

import type {
  ApiFromModules,
  FilterApi,
  FunctionReference,
} from "convex/server";

declare const fullApi: ApiFromModules<{
  enrollment: typeof enrollment;
  identitySync: typeof identitySync;
  r2: typeof r2;
  r2Node: typeof r2Node;
  researchEnrollment: typeof researchEnrollment;
  researchR2: typeof researchR2;
}>;

/**
 * A utility for referencing Convex functions in your app's public API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = api.myModule.myFunction;
 * ```
 */
export declare const api: FilterApi<
  typeof fullApi,
  FunctionReference<any, "public">
>;

/**
 * A utility for referencing Convex functions in your app's internal API.
 *
 * Usage:
 * ```js
 * const myFunctionReference = internal.myModule.myFunction;
 * ```
 */
export declare const internal: FilterApi<
  typeof fullApi,
  FunctionReference<any, "internal">
>;

export declare const components: {};
