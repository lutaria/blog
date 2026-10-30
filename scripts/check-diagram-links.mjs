import assert from 'node:assert/strict';

const pageUrl = process.argv[2];
assert(pageUrl, 'Usage: node scripts/check-diagram-links.mjs <page-url>');

// Direct navigation uses a document Accept header, unlike an <img> request.
const headers = {
  Accept: 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
};
const page = await fetch(pageUrl, { headers });
assert.equal(page.status, 200, `Cannot open ${pageUrl}`);
const html = await page.text();
const figures = [...html.matchAll(/<a\b[^>]*class="[^"]*\bsvg-link\b[^"]*"[^>]*>/g)];
assert(figures.length > 0, 'No diagram links found');

for (const [tag] of figures) {
  const href = tag.match(/\bhref="([^"]+)"/)?.[1];
  assert(href, 'Diagram link has no href');
  const target = new URL(href.replaceAll('&amp;', '&'), pageUrl);
  const response = await fetch(target, { headers });
  assert.equal(response.status, 200, `Opening the diagram returns ${response.status}: ${target}`);
  assert.match(response.headers.get('content-type') ?? '', /image\/svg\+xml/, `Not an SVG: ${target}`);
  const svg = await response.text();
  assert.match(svg, /<svg\b/, `Missing SVG document: ${target}`);
  assert.doesNotMatch(svg, /404: Not found/);
  console.log(`OK ${target}`);
}
