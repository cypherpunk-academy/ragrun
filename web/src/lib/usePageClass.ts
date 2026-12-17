import { useEffect } from "react";

/** Body class for the page background (reader vs. catalog pages). */
export function usePageClass(cls: string) {
  useEffect(() => {
    document.body.classList.add(cls);
    return () => document.body.classList.remove(cls);
  }, [cls]);
}

/** Browser tab title. */
export function useTitle(title: string | null | undefined) {
  useEffect(() => {
    document.title = title ? `${title} · Philo` : "Philo · Lesen";
  }, [title]);
}
