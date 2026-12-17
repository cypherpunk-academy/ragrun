const stroke = { fill: "none", stroke: "currentColor", strokeLinecap: "round", strokeLinejoin: "round" } as const;

export const Bubble = ({ w = 1.6 }: { w?: number }) => (
  <svg viewBox="0 0 24 24" {...stroke} strokeWidth={w} aria-hidden="true"><path d="M4 5h16v11H9l-5 4z" /></svg>
);
export const Pen = () => (
  <svg viewBox="0 0 24 24" {...stroke} strokeWidth={1.6} aria-hidden="true">
    <path d="M12 20h9" /><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" />
  </svg>
);
export const Dots = () => (
  <svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
    <circle cx="5" cy="12" r="1.8" /><circle cx="12" cy="12" r="1.8" /><circle cx="19" cy="12" r="1.8" />
  </svg>
);
export const Plus = () => (
  <svg viewBox="0 0 24 24" {...stroke} strokeWidth={2} aria-hidden="true"><path d="M12 5v14M5 12h14" /></svg>
);
export const Hamburger = () => (
  <svg viewBox="0 0 24 24" {...stroke} strokeWidth={1.8} aria-hidden="true"><path d="M5 7h14M5 12h14M5 17h14" /></svg>
);
