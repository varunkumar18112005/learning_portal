import { Suspense } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { CodeRunner } from "@/components/CodeRunner";
import { Spinner } from "@/components/ui";
import { VizById } from "@/viz/registry";
import { cn } from "@/lib/utils";

const VIZ_RE = /^::viz\[([a-z0-9-]+)\]\s*$/gm;

function MarkdownChunk({ text, runnable }: { text: string; runnable: boolean }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
      components={{
        code({ className, children, ...props }) {
          const match = /language-(\w+)/.exec(className || "");
          const value = String(children).replace(/\n$/, "");
          if (match || value.includes("\n")) {
            return <CodeRunner code={value} language={match?.[1] ?? "text"} runnable={runnable && !!match} />;
          }
          return (
            <code className={className} {...props}>
              {children}
            </code>
          );
        },
        pre({ children }) {
          return <>{children}</>;
        },
        a({ href, children }) {
          const external = href?.startsWith("http");
          return (
            <a href={href} target={external ? "_blank" : undefined} rel={external ? "noopener noreferrer" : undefined}>
              {children}
            </a>
          );
        },
      }}
    >
      {text}
    </ReactMarkdown>
  );
}

/** Renders lesson Markdown with LaTeX math, runnable code and `::viz[id]` embeds. */
export function Markdown({ children, className, runnable = true }: { children: string; className?: string; runnable?: boolean }) {
  const parts: { kind: "md" | "viz"; value: string }[] = [];
  let last = 0;
  for (const m of children.matchAll(VIZ_RE)) {
    if (m.index! > last) parts.push({ kind: "md", value: children.slice(last, m.index) });
    parts.push({ kind: "viz", value: m[1] });
    last = m.index! + m[0].length;
  }
  if (last < children.length) parts.push({ kind: "md", value: children.slice(last) });

  return (
    <div className={cn("prose-lesson", className)}>
      {parts.map((p, i) =>
        p.kind === "md" ? (
          <MarkdownChunk key={i} text={p.value} runnable={runnable} />
        ) : (
          <Suspense key={i} fallback={<div className="flex h-40 items-center justify-center"><Spinner /></div>}>
            <div className="not-prose my-5">
              <VizById id={p.value} />
            </div>
          </Suspense>
        ),
      )}
    </div>
  );
}
