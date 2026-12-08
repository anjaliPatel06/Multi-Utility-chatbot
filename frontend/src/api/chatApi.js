import { apiClient, getApiBaseUrl, getStoredAccessToken, setStoredAccessToken } from './client'
import { cacheApprovalToken } from './approvalsApi'

export async function listModels() {
  const { data } = await apiClient.get('/api/models')
  return data
}

export async function listThreads() {
  const { data } = await apiClient.get('/api/threads')
  return data
}

export async function createThread(threadId = null) {
  const { data } = await apiClient.post('/api/threads', threadId ? { thread_id: threadId } : {})
  return data
}

export async function getThreadMessages(threadId) {
  const { data } = await apiClient.get(`/api/threads/${encodeURIComponent(threadId)}/messages`)
  if (data?.pending_approval) cacheApprovalToken(data.pending_approval)
  return data
}

export async function sendChatMessage({ message, threadId, modelName, memoryEnabled = true }) {
  const { data } = await apiClient.post('/api/chat', {
    message,
    thread_id: threadId,
    model_name: modelName,
    memory_enabled: memoryEnabled,
  })
  if (data?.pending_approval) cacheApprovalToken(data.pending_approval)
  return data
}

export async function streamChatMessage(
  { message, threadId, modelName, memoryEnabled = true },
  handlers = {}
) {
  const baseUrl = getApiBaseUrl()
  const token = getStoredAccessToken()
  const doFetch = (tok) => {
    const headers = { 'Content-Type': 'application/json' }
    if (tok) {
      headers.Authorization = `Bearer ${tok}`
    }
    return fetch(`${baseUrl}/api/chat/stream`, {
      method: 'POST',
      headers,
      credentials: 'include',
      body: JSON.stringify({
        message,
        thread_id: threadId,
        model_name: modelName,
        memory_enabled: memoryEnabled,
      }),
    })
  }

  let res = await doFetch(token)
  if (res.status === 401) {
    try {
      const refRes = await fetch(`${baseUrl}/auth/refresh`, {
        method: 'POST',
        credentials: 'include',
      })
      if (refRes.ok) {
        const refData = await refRes.json()
        const newTok = refData?.access_token
        if (newTok) {
          setStoredAccessToken(newTok)
          res = await doFetch(newTok)
        }
      } else {
        setStoredAccessToken('')
        window.dispatchEvent(new CustomEvent('auth:session-expired'))
      }
    } catch {
      setStoredAccessToken('')
      window.dispatchEvent(new CustomEvent('auth:session-expired'))
    }
  }

  if (!res.ok) {
    let errText = `Chat stream failed (${res.status})`
    try {
      const errJson = await res.json()
      if (errJson?.error) errText = errJson.error
    } catch {
      // ignore non-json error
    }
    throw new Error(errText)
  }

  const reader = res.body?.getReader()
  if (!reader) {
    throw new Error('Streaming response body unavailable')
  }

  const decoder = new TextDecoder()
  let buffer = ''

  const dispatchBlock = (block) => {
    const lines = block.split(/\r?\n/)
    let eventName = 'message'
    const dataLines = []
    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim()
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trimStart())
      }
    }
    if (dataLines.length === 0) return
    let parsed = {}
    try {
      parsed = JSON.parse(dataLines.join('\n'))
    } catch {
      return
    }
    if (parsed?.pending_approval) {
      cacheApprovalToken(parsed.pending_approval)
    }
    const fn = handlers[`on_${eventName}`] || handlers[eventName]
    if (typeof fn === 'function') {
      fn(parsed)
    }
  }

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const parts = buffer.split(/\r?\n\r?\n/)
    buffer = parts.pop() || ''
    for (const part of parts) {
      if (part.trim()) dispatchBlock(part)
    }
  }
  if (buffer.trim()) {
    dispatchBlock(buffer)
  }
}
