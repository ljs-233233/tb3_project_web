// Render TeX at build time (HTML for looks + MathML for screen readers); the site loads
// docs/assets/vendor/katex/katex.min.css and its fonts, copied by website/build.py.
// stdin: JSON [{tex, display}], stdout: JSON [html]. Used by website/build.py.
const katex = require('katex');
let input = '';
process.stdin.on('data', (d) => { input += d; });
process.stdin.on('end', () => {
  const items = JSON.parse(input);
  const out = items.map(({ tex, display }) => katex.renderToString(tex, {
    output: 'htmlAndMathml', displayMode: !!display, throwOnError: false, strict: 'ignore', trust: false,
  }));
  process.stdout.write(JSON.stringify(out));
});
