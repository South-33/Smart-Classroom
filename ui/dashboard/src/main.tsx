import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { LcdTerminalWindow } from "./components/LcdTerminalWindow";
import "./styles.css";

const isLcdWindow =
  new URLSearchParams(window.location.search).get("window") === "lcd" ||
  window.location.hash === "#lcd";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    {isLcdWindow ? <LcdTerminalWindow /> : <App />}
  </StrictMode>,
);

