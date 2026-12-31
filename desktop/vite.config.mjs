import { createHash } from 'node:crypto'
import { readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const root = fileURLToPath(new URL('.', import.meta.url))
const hash = (bytes) => createHash('sha256').update(bytes).digest('hex')

// Match src/desk/bundle.py across Windows checkouts with LF or CRLF.
function sourceId() {
  const inputs = ['index.html', 'package.json', 'package-lock.json', 'tsconfig.json', 'vite.config.mjs']
  function walk(directory) {
    for (const entry of readdirSync(join(root, directory), { withFileTypes: true })) {
      const path = directory + '/' + entry.name
      if (entry.isDirectory()) walk(path)
      else if (entry.isFile()) inputs.push(path)
    }
  }
  walk('src')
  return hash(
    inputs
      .sort()
      .map(
        (name) => name + '\0' + hash(readFileSync(join(root, name), 'utf8').replaceAll('\r\n', '\n')) + '\n',
      )
      .join(''),
  )
}

let sourceBeforeBuild

export default defineConfig({
  plugins: [
    {
      name: 'strip-jspsych-fonts',
      transform(code, id) {
        if (id.replaceAll('\\', '/').endsWith('/jspsych/css/jspsych.css')) {
          return { code: code.replace(/@font-face\s*\{[^}]*\}\s*/g, ''), map: null }
        }
      },
    },
    {
      name: 'desk-release',
      apply: 'build',
      buildStart() {
        sourceBeforeBuild = sourceId()
      },
      writeBundle({ dir }, bundle) {
        const source = sourceId()
        if (source !== sourceBeforeBuild) this.error('构建期间界面源码有变动，请重新构建。')
        const files = Object.fromEntries(
          Object.keys(bundle)
            .sort()
            .map((name) => [name, hash(readFileSync(join(dir, name)))]),
        )
        writeFileSync(join(dir, 'release.json'), JSON.stringify({ format: 1, source, files }, null, 2) + '\n')
      },
    },
  ],
})
