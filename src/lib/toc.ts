import type { MarkdownHeading } from 'astro';

export interface TocNode {
  heading: MarkdownHeading;
  children: TocNode[];
}

// Articles nest headings up to three levels (h2 → h3 → h4). The table of
// contents mirrors that outline, so a heading is reachable from the TOC at the
// same depth it appears in the article.
export function buildToc(headings: MarkdownHeading[]): TocNode[] {
  const roots: TocNode[] = [];
  const stack: TocNode[] = [];

  for (const heading of headings) {
    if (heading.depth < 2 || heading.depth > 4) continue;

    while (stack.length > 0 && stack[stack.length - 1].heading.depth >= heading.depth) {
      stack.pop();
    }

    const node: TocNode = { heading, children: [] };
    const parent = stack[stack.length - 1];
    if (parent) parent.children.push(node);
    else roots.push(node);
    stack.push(node);
  }

  return roots;
}
