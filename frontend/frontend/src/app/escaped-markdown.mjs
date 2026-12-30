/**
 * Normalize only escaped Markdown delimiters in text, leaving code and
 * ordinary backslashes (such as those in paths) untouched.
 * @param {string} text
 */
export function normalizeEscapedMarkdown(text) {
  return text
    .split(/(```[\s\S]*?(?:```|$)|~~~[\s\S]*?(?:~~~|$)|`[^`\n]*`)/g)
    .map((part) => {
      if (
        part.startsWith("```") ||
        part.startsWith("~~~") ||
        part.startsWith("`")
      ) {
        return part;
      }

      return part
        .replace(/\\\*\\\*(?=\S)([^\n]*?\S)\\\*\\\*/g, "**$1**")
        .replace(/\\_\\_(?=\S)([^\n]*?\S)\\_\\_/g, "__$1__")
        .replace(/\\\*(?=\S)([^\n]*?\S)\\\*/g, "*$1*")
        .replace(/\\_(?=\S)([^\n]*?\S)\\_/g, "_$1_")
        .replace(/(^|\n)([ \t]*)\\(#{1,6})(?=\s)/g, "$1$2$3")
        .replace(/(^|\n)([ \t]*)\\([-+*])(?=\s)/g, "$1$2$3")
        .replace(/(^|\n)([ \t]*\d+)\\\.(?=\s)/g, "$1$2.");
    })
    .join("");
}
