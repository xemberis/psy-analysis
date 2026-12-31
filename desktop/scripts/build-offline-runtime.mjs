import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'

const root = dirname(dirname(fileURLToPath(import.meta.url)))
const outDir = join(root, '..', 'src', 'desk', 'experiment', 'assets')
mkdirSync(outDir, { recursive: true })

await build({
  entryPoints: [join(root, 'src', 'experiment', 'runtime', 'offlineEntry.ts')],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['es2020'],
  outfile: join(outDir, 'jspsych-runner.iife.js'),
  legalComments: 'none',
})

const jspsychCss = readFileSync(join(root, 'node_modules', 'jspsych', 'css', 'jspsych.css'), 'utf8')
  .replace(/@font-face\s*\{[^}]*\}\s*/g, '')
const runnerCss = readFileSync(join(root, 'src', 'experiment', 'runtime', 'runner.css'), 'utf8')
writeFileSync(join(outDir, 'jspsych-runner.css'), jspsychCss + '\n' + runnerCss, 'utf8')
