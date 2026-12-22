import type { Metadata, Viewport } from "next";
import localFont from "next/font/local";
import Link from "next/link";
import { REPO_URL } from "./data/results";
import { Nav } from "./nav";
import "./globals.css";

// IBM Plex, SIL Open Font License (fonts/OFL.txt), served from this site.
const sans = localFont({
  variable: "--font-sans",
  src: [
    { path: "./fonts/ibm-plex-sans-latin-400-normal.woff2", weight: "400" },
    { path: "./fonts/ibm-plex-sans-latin-600-normal.woff2", weight: "600" },
  ],
});
const mono = localFont({
  variable: "--font-mono",
  preload: false,
  src: [
    { path: "./fonts/ibm-plex-mono-latin-400-normal.woff2", weight: "400" },
    { path: "./fonts/ibm-plex-mono-latin-600-normal.woff2", weight: "600" },
  ],
});

export const metadata: Metadata = {
  title: "Pneumonia detection on chest X-rays, in your browser",
  description:
    "A research demo: two small neural networks check a chest X-ray for pneumonia on your own device. Test results, training details and limitations included.",
  // A plain film square; avoids a favicon request that would 404.
  icons: {
    icon: "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'><rect width='16' height='16' rx='2' fill='%230b0d0e'/><path d='M4 4h3v8H4zM9 4h3v8H9z' fill='%239fb4b8'/></svg>",
  },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f4f3ef" },
    { media: "(prefers-color-scheme: dark)", color: "#0e1214" },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body>
        <a className="skip" href="#main">
          Skip to content
        </a>
        <header className="masthead">
          <div className="wrap">
            <Link href="/" className="wordmark">
              Pneumonia detection <span>research demo</span>
            </Link>
            <Nav />
          </div>
        </header>
        <main id="main" className="wrap" tabIndex={-1}>
          {children}
        </main>
        <footer className="colophon">
          <div className="wrap">
            <p>A research demo, not a medical device. Do not use it for clinical decisions.</p>
            <p>
              X-rays: Kermany, Zhang and Goldbaum,{" "}
              <a href="https://data.mendeley.com/datasets/rscbjbr9sj/3">Mendeley Data rscbjbr9sj</a>,{" "}
              <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. <a href={REPO_URL}>Source on GitHub</a>.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
