import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// The config runs in Node, but this project's tsconfig does not pull in
// Node's ambient types; declare the one global the file reads.
declare const process: { env: Record<string, string | undefined> }

// Optional operator token for the backend API. When set, the dev proxy proves
// it on every proxied request so the browser keeps working against a
// token-gated backend.
const serverToken = process.env.ALKAI_SERVER_TOKEN

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // dev 走同源代理，摆脱后端 CORS 白名单对 5173 端口的硬依赖；
    // 前端 dev 默认 API_BASE=''（见 api/rest.ts 的 resolveApiBase）。
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        ...(serverToken !== undefined && serverToken !== ''
          ? { headers: { 'x-alkaid-token': serverToken } }
          : {}),
        configure: (proxy) => {
          // vite 的 ProxyServer 类型未暴露 EventEmitter.on，按最小结构声明
          const emitter = proxy as unknown as {
            on(
              event: 'proxyRes',
              listener: (
                proxyRes: { headers: Record<string, string | string[] | undefined> },
                req: unknown,
                res: { setHeader(name: string, value: string): void; flushHeaders(): void },
              ) => void,
            ): void
          }
          emitter.on('proxyRes', (proxyRes, _req, res) => {
            const contentType = proxyRes.headers['content-type']
            if (typeof contentType === 'string' && contentType.includes('text/event-stream')) {
              // SSE 必须逐帧到达：no-transform 阻止中间层压缩缓冲，
              // 立即刷出响应头，避免首个事件被攒在代理里。
              res.setHeader('Cache-Control', 'no-cache, no-transform')
              res.setHeader('X-Accel-Buffering', 'no')
              res.flushHeaders()
            }
          })
        },
      },
    },
  },
})
