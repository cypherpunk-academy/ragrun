import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "../../app/reader/assets/book.css";
import "./styles/reader.css";
import "./styles/catalog.css";
import App from "./App";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
