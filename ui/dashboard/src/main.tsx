import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { prefetchGet } from "./api";
import "./styles.css";
import "./design.css";

prefetchGet("/api/v1/bootstrap");

const fontStylesheet = document.createElement("link");
fontStylesheet.rel = "stylesheet";
fontStylesheet.href = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap";
document.head.appendChild(fontStylesheet);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);

