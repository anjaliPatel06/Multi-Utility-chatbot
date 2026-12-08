import { apiClient } from './client'

const TOKEN_STORAGE_KEY = 'agentos_hitl_resume_tokens'
const memoryTokenCache = new Map()

function readTokenStore() {
  try {
    const lsRaw = localStorage.getItem(TOKEN_STORAGE_KEY)
    const ssRaw = sessionStorage.getItem(TOKEN_STORAGE_KEY)
    return {
      ...(lsRaw ? JSON.parse(lsRaw) : {}),
      ...(ssRaw ? JSON.parse(ssRaw) : {}),
    }
  } catch {
    return {}
  }
}

export function cacheApprovalToken(approval) {
  if (!approval || !approval.approval_id || !approval.resume_token) return
  const aid = String(approval.approval_id)
  const tok = String(approval.resume_token)
  memoryTokenCache.set(aid, tok)
  try {
    const store = readTokenStore()
    store[aid] = tok
    const keys = Object.keys(store)
    if (keys.length > 25) {
      delete store[keys[0]]
    }
    const serialized = JSON.stringify(store)
    localStorage.setItem(TOKEN_STORAGE_KEY, serialized)
    sessionStorage.setItem(TOKEN_STORAGE_KEY, serialized)
  } catch {
    // ignore storage quota / SSR errors
  }
}

export function getCachedApprovalToken(approvalId) {
  if (!approvalId) return ''
  const aid = String(approvalId)
  if (memoryTokenCache.has(aid)) return memoryTokenCache.get(aid) || ''
  const store = readTokenStore()
  return store[aid] || ''
}

export async function listApprovals(params = {}) {
  const { data } = await apiClient.get('/api/approvals', { params })
  for (const app of data?.approvals || []) {
    cacheApprovalToken(app)
  }
  return data
}

export async function getApprovalDetail(approvalId) {
  const { data } = await apiClient.get(`/api/approvals/${encodeURIComponent(approvalId)}`)
  if (data?.approval) cacheApprovalToken(data.approval)
  return data
}

export async function submitApprovalDecision(
  approvalId,
  action,
  { reason = '', autoResume = true, modelName = null, resumeToken = '' } = {}
) {
  const payload = {
    reason,
    auto_resume: autoResume,
  }
  if (modelName) payload.model_name = modelName
  const tok = String(resumeToken || getCachedApprovalToken(approvalId) || '').trim()
  if (tok) payload.resume_token = tok
  const { data } = await apiClient.post(
    `/api/approvals/${encodeURIComponent(approvalId)}/${action}`,
    payload
  )
  if (data?.pending_approval) cacheApprovalToken(data.pending_approval)
  return data
}
