import { createRoot } from "react-dom/client";
import App from "./App";
import { prefetchGet } from "./api";
import "./styles.css";
import "./design.css";
import "./layout.css";
import "./views.css";
import "./timeline.css";

prefetchGet("/api/v1/bootstrap");
// Vite can reevaluate this entry when a view also exports a data helper.
const root = import.meta.hot?.data.root ?? createRoot(document.getElementById("root")!);
if (import.meta.hot) import.meta.hot.data.root = root;
root.render(<App />);
