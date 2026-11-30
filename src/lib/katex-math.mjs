import katex from 'katex';

// Articles write math in LaTeX. KaTeX renders it, but it has no notion of
// equation numbers or cross references, so this plugin fills that in before
// rendering:
//
// - every display equation is numbered in document order, shown with \tag;
// - `\label{...}` names the number of its equation;
// - `\eqref{...}` becomes that number, e.g. `(3)`.
//
// Only the rendered math changes; the Markdown source keeps its LaTeX.
const LABEL = /\\label\{([^}]+)\}/g;
const EQREF = /\\eqref\{([^}]+)\}/g;

function collectLabels(root) {
  const numbers = new Map();
  let equation = 0;

  const walk = (node) => {
    if (node.type === 'math') {
      equation += 1;
      for (const [, label] of node.value.matchAll(LABEL)) {
        numbers.set(label, equation);
      }
    }
    if (Array.isArray(node.children)) node.children.forEach(walk);
  };

  walk(root);
  return numbers;
}

function render(value, displayMode) {
  return katex
    .renderToString(value, {
      displayMode,
      throwOnError: true,
      strict: false,
    })
    // Pagefind reads both the visual HTML and the MathML annotation, so a
    // formula would otherwise show up twice as raw LaTeX in search excerpts.
    .replace(/^<span class="katex(-display)?"/, '<span class="katex$1" data-pagefind-ignore');
}

export default {
  name: 'katex-math',
  before(root, context) {
    context.data.equationLabels = collectLabels(root);
    context.data.equationCount = 0;
  },
  math(node, context) {
    context.data.equationCount += 1;
    const value = node.value
      .replace(LABEL, '')
      .replace(EQREF, (_, label) => {
        const number = context.data.equationLabels.get(label);
        return number === undefined ? '(??)' : `(${number})`;
      })
      .trim();

    return {
      type: 'html',
      value: render(`${value}\\tag{${context.data.equationCount}}`, true),
    };
  },
  inlineMath(node, context) {
    const value = node.value.replace(EQREF, (_, label) => {
      const number = context.data.equationLabels.get(label);
      return number === undefined ? '(??)' : `(${number})`;
    });

    return { type: 'html', value: render(value, false) };
  },
};
