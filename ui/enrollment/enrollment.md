# Enrollment website

`ui/enrollment/` owns the React/Vite browser enrollment UI, face guidance and
capture interactions, tests and static assets. `backend/` owns the shared
Convex API and functions; the browser does not run Jetson inference. Do not
move dashboard enrollment administration here: it is an operator-only page
inside the single dashboard application.

Run `pnpm --dir ui/enrollment test` and `pnpm --dir ui/enrollment build` from
the repository root. The **enrollment Vercel project** uses Root Directory
`ui/enrollment`, with its own `vercel.json` (`pnpm build`, output `dist`).
Keep **Include source files outside of the Root Directory in the Build Step**
enabled in Vercel: this pnpm workspace imports the shared `backend/` package
from the repository root. Vercel's monorepo-aware install uses the root
`pnpm-workspace.yaml` and `pnpm-lock.yaml`; do not copy dependencies here.
Supply only the authorized public `VITE_CONVEX_URL` to the frontend; never
put a backend admin key or other secret in a `VITE_` variable. Vercel builds
the frontend, not the Convex backend deployment. See the
[two-site setup](../dashboard/dashboard.md#two-vercel-projects).
