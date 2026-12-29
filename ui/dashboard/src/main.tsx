import { createRoot } from "react-dom/client";
import App from "./App";
import { prefetchGet } from "./api";
import "@fontsource-variable/inter";
import "./styles.css";
import "./design.css";
import "./layout.css";
import "./views.css";
import "./attendance.css";
import "./timeline.css";

prefetchGet("/api/v1/bootstrap");
const root = import.meta.hot?.data.root ?? createRoot(document.getElementById("root")!);
if (import.meta.hot) import.meta.hot.data.root = root;
root.render(<App />);
