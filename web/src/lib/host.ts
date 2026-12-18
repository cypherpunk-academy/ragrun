import { createContext, useContext } from "react";

/** Set by the reader inside Claude (MCP App): catalog pages show a way back to the text
 *  instead of the home link and the sign-in line. */
export type EmbeddedHost = { backLabel: string; onBack: () => void };
export const EmbeddedHostContext = createContext<EmbeddedHost | null>(null);
export const useEmbeddedHost = () => useContext(EmbeddedHostContext);
