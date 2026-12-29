export function json(body: unknown): RequestInit {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
}
export function form(data: FormData): RequestInit {
  return { method: 'POST', body: data }
}
async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers)
  headers.set('X-Psy-Client', 'desktop')
  let response: Response
  try {
    response = await fetch('/v1' + path, {
      ...init,
      headers,
      cache: 'no-store',
      credentials: 'same-origin',
      redirect: 'error',
    })
  } catch {
    throw new Error('本机工作台连接中断，请检查启动器后再试。')
  }
  if (!response.ok) {
    const problem = await response.json().catch(() => ({}))
    throw new Error(
      typeof problem.detail === 'string' ? problem.detail : '操作没有完成，请检查输入和项目状态。',
    )
  }
  return response
}
export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  return (await request(path, init)).json()
}
export async function download(
  path: string,
  filename: string | ((response: Response) => string),
  init?: RequestInit,
): Promise<void> {
  const response = await request(path, init)
  const url = URL.createObjectURL(await response.blob())
  const a = document.createElement('a')
  a.href = url
  const name = typeof filename === 'string' ? filename : filename(response)
  a.download = name.replace(/[<>:"\/\\|?*]/g, '_')
  document.body.append(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 60000)
}
export async function connect() {
  const token = new URLSearchParams(location.hash.slice(1)).get('launch')
  if (token) {
    history.replaceState(null, '', location.pathname)
    await api('/session', { method: 'POST', headers: { 'X-Psy-Ticket': token }, body: '{}' })
  }
}
