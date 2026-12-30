"use client";

import ReactMarkdown from "react-markdown";
import { normalizeEscapedMarkdown } from "./escaped-markdown.mjs";

export default function ChatMarkdown({ children }: { children: string }) {
  return (
    <div className="message-markdown">
      <ReactMarkdown skipHtml>
        {normalizeEscapedMarkdown(children)}
      </ReactMarkdown>
    </div>
  );
}
