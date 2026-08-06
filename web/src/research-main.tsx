import React from "react";
import ReactDOM from "react-dom/client";
import { ConvexProvider, ConvexReactClient } from "convex/react";
import ResearchEnrollment from "./ResearchEnrollment";
import "./styles.css";

function cleanEnvValue(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.trim().replace(/^['"]|['"]$/g, "").trim();
}

const convexUrl = cleanEnvValue(import.meta.env.VITE_CONVEX_URL);
const enrollmentStorage = cleanEnvValue(import.meta.env.VITE_ENROLLMENT_STORAGE);
const convexClient = convexUrl ? new ConvexReactClient(convexUrl) : null;

function ResearchApp() {
  if (!convexClient || enrollmentStorage !== "convex-r2") {
    return (
      <main className="station-shell">
        <section className="empty-panel setup-error">
          <h1>Research enrollment is not configured</h1>
          <p>
            This build is missing the Convex/R2 environment required by the isolated research scan.
          </p>
        </section>
      </main>
    );
  }

  return (
    <ConvexProvider client={convexClient}>
      <ResearchEnrollment />
    </ConvexProvider>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <ResearchApp />
  </React.StrictMode>,
);
