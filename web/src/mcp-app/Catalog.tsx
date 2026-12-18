// Author and series pages inside the reader: the web reader's own pages, in a router kept in memory
// (the view has no address of its own); data comes through the host bridge (setCatalogSource).
import { useEffect } from "react";
import { MemoryRouter, Route, Routes, useParams } from "react-router-dom";
import { EmbeddedHostContext } from "../lib/host";
import AuthorPage from "../pages/AuthorPage";
import SeriesPage from "../pages/SeriesPage";

export type CatalogEntry = { pathname: string; state?: unknown };

/** A link to a chapter (/lesen/…) leaves the catalog and opens the chapter in the reader. */
function OpenChapter({ onOpen }: { onOpen: (sourceId: string, segment?: string) => void }) {
  const { sourceId = "", segment } = useParams();
  useEffect(() => { onOpen(sourceId, segment); }, [sourceId, segment, onOpen]);
  return null;
}

function Back({ onBack }: { onBack: () => void }) {
  useEffect(() => { onBack(); }, [onBack]);
  return null;
}

export default function Catalog({ entry, height, onBack, onOpen }: {
  entry: CatalogEntry; height?: number;
  onBack: () => void; onOpen: (sourceId: string, segment?: string) => void;
}) {
  return (
    <EmbeddedHostContext.Provider value={{ backLabel: "Zum Text", onBack }}>
      <div className="mr mr-full mr-catalog" style={height ? { height } : undefined}>
        <div className="mr-scroll">
          <MemoryRouter initialEntries={[entry]}>
            <Routes>
              <Route path="/autor/:slug" element={<AuthorPage />} />
              <Route path="/reihe/:id" element={<SeriesPage />} />
              <Route path="/lesen/:sourceId/:segment?" element={<OpenChapter onOpen={onOpen} />} />
              <Route path="*" element={<Back onBack={onBack} />} />
            </Routes>
          </MemoryRouter>
        </div>
      </div>
    </EmbeddedHostContext.Provider>
  );
}
