import { apiClient } from './client'

export async function listApprovals(params = {}) {
  const { data } = await apiClient.get('/api/approvals', { params })
  return data
}

export async function getApprovalDetail(approvalId) {
  const { data } = await apiClient.get(`/api/approvals/${encodeURIComponent(approvalId)}`)
  return data
}

export async function submitApprovalDecision(approvalId, action, { reason = '', autoResume = true, modelName = null } = {}) {
  const payload = {
    reason,
    auto_resume: autoResume,
  }
  if (modelName) payload.model_name = modelName
  const { data } = await apiClient.post(
    `/api/approvals/${encodeURIComponent(approvalId)}/${action}`,
    payload
  )
  return data
}
