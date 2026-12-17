import { createContext, useCallback, useContext, useRef, useState, type ReactNode } from "react";

type Toast = { message: ReactNode; detail?: string } | null;
const ToastContext = createContext<(message: ReactNode, detail?: string) => void>(() => {});
export const useToast = () => useContext(ToastContext);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [toast, setToast] = useState<Toast>(null);
  const [shown, setShown] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  const show = useCallback((message: ReactNode, detail?: string) => {
    setToast({ message, detail });
    setShown(true);
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setShown(false), detail ? 9000 : 2500);
  }, []);
  return (
    <ToastContext.Provider value={show}>
      {children}
      <div className={"toast" + (shown ? " show" : "")} role="status" aria-live="polite">
        {toast && (
          <>
            <div className="row">
              <span>{toast.message}</span>
              <button aria-label="Schließen" onClick={() => setShown(false)}>×</button>
            </div>
            {toast.detail && <code>{toast.detail}</code>}
          </>
        )}
      </div>
    </ToastContext.Provider>
  );
}
