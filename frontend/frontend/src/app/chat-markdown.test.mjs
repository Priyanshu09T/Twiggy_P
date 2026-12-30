import assert from "node:assert/strict";
import test from "node:test";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ReactMarkdown from "react-markdown";
import { normalizeEscapedMarkdown } from "./escaped-markdown.mjs";

function renderMarkdown(text) {
  return renderToStaticMarkup(
    createElement(ReactMarkdown, {
      skipHtml: true,
    }, normalizeEscapedMarkdown(text)),
  );
}

test("renders escaped bold restaurant names as Markdown", () => {
  assert.match(
    renderMarkdown(String.raw`\*\*Chatut Hotel\*\*`),
    /<strong>Chatut Hotel<\/strong>/,
  );
});

test("renders headings, lists, paragraphs, links, and code safely", () => {
  const html = renderMarkdown(
    [
      "## Options",
      "",
      "- **Chaat Hub** — 4.7/5",
      "- Royal Point",
      "",
      "1. Masala Dosa",
      "2. Rava Upma",
      "",
      "A useful [menu](https://example.com).",
      "",
      "An unsafe [link](javascript:alert(1)).",
      "",
      "```text",
      String.raw`\*\*not bold in code\*\*`,
      "```",
      "",
      "<img src=x onerror=alert(1)>",
    ].join("\n"),
  );

  assert.match(html, /<h2>Options<\/h2>/);
  assert.match(html, /<ul>\s*<li><strong>Chaat Hub<\/strong>/);
  assert.match(html, /<li>Royal Point<\/li>/);
  assert.match(html, /<ol>\s*<li>Masala Dosa<\/li>/);
  assert.match(html, /<p>A useful <a href="https:\/\/example\.com">menu<\/a>\.<\/p>/);
  assert.doesNotMatch(html, /href="javascript:/);
  assert.match(html, /<pre><code class="language-text">/);
  assert.match(html, /\\\*\\\*not bold in code\\\*\\\*/);
  assert.doesNotMatch(html, /<img|onerror=/);
});

test("does not strip ordinary backslashes or unescape unpaired markers", () => {
  const text = String.raw`Path C:\Users\Diner; unpaired \* remains.`;
  assert.equal(normalizeEscapedMarkdown(text), text);
});
