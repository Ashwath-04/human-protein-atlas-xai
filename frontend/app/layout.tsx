import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";
import Nav from "@/components/Nav";
import { InputProvider } from "@/components/InputProvider";
import { DISCLAIMER } from "@/lib/constants";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "HPA Protein Localization · Explainable AI",
  description:
    "Multi-label protein localization on Human Protein Atlas 4-channel microscopy with MobileNetV2 and Grad-CAM.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col font-sans">
        <InputProvider>
          <Nav />
          <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-10">{children}</main>
        </InputProvider>
        <footer className="border-t border-line">
          <div className="mx-auto max-w-6xl px-4 py-6 text-xs leading-relaxed text-muted">
            <p><strong className="text-ink-2">Disclaimer.</strong> {DISCLAIMER}</p>
            <p className="mt-2">
              Images: Human Protein Atlas (proteinatlas.org), Kaggle &ldquo;Human Protein Atlas Image Classification&rdquo; competition data.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
