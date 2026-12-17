import type { DetailedHTMLProps, HTMLAttributes } from "react";

type El = DetailedHTMLProps<HTMLAttributes<HTMLElement>, HTMLElement> & { for?: string };

declare module "react" {
  // eslint-disable-next-line @typescript-eslint/no-namespace
  namespace JSX {
    interface IntrinsicElements {
      "markdown-toolbar": El;
      "md-bold": El;
      "md-italic": El;
      "md-quote": El;
      "md-unordered-list": El;
      "md-link": El;
    }
  }
}
