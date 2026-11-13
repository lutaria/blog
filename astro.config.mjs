import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import sitemap from '@astrojs/sitemap';
import { satteri } from '@astrojs/markdown-satteri';
import codeTheme from './src/lib/code-theme.mjs';
import katexMath from './src/lib/katex-math.mjs';

export default defineConfig({
  site: 'https://lutaria.github.io',
  base: '/blog',
  trailingSlash: 'always',
  output: 'static',
  integrations: [mdx(), sitemap()],
  markdown: {
    // Articles write math in LaTeX; katexMath renders `$...$` and `$$...$$`
    // with KaTeX and resolves \label / \eqref inside the math source.
    processor: satteri({
      features: { math: true, rawHtml: true },
      mdastPlugins: [katexMath],
    }),
    shikiConfig: { theme: codeTheme },
  },
  vite: {
    build: {
      // SvgDiagram links to the original diagram, so SVGs must stay real files
      // instead of inlined data URIs (browsers block top-level data: URLs).
      assetsInlineLimit: (filePath) => (filePath.endsWith('.svg') ? false : undefined),
    },
  },
});
