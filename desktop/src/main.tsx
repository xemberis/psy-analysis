import { createRoot } from 'react-dom/client'
import './styles.css'
import App from './App'
import { connect } from './api'

const root = createRoot(document.getElementById('root')!)
root.render(
  <div role="status" className="panel">
    正在连接本机研究工作台…
  </div>,
)
connect()
  .then(() => root.render(<App />))
  .catch((e) =>
    root.render(
      <main className="panel">
        <h1>未能打开本机项目</h1>
        <p>{e.message}</p>
        <p>请通过研究工作台启动器重新打开。</p>
      </main>,
    ),
  )
