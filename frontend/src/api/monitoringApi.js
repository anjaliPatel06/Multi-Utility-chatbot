import { apiClient } from './client'

export async function getMonitoringOverview(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/overview', { params })
  return data
}

export async function getMonitoringExecutions(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/executions', { params })
  return data
}

export async function getExecutionDetail(executionId) {
  const { data } = await apiClient.get(`/api/monitoring/executions/${encodeURIComponent(executionId)}`)
  return data
}

export async function getMonitoringAgents(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/agents', { params })
  return data
}

export async function getMonitoringTools(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/tools', { params })
  return data
}

export async function getLlmUsage(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/llm-usage', { params })
  return data
}

export async function getMonitoringAlerts(params = {}) {
  const { data } = await apiClient.get('/api/monitoring/alerts', { params })
  return data
}

export async function ackAlert(alertId) {
  const { data } = await apiClient.post(`/api/monitoring/alerts/${encodeURIComponent(alertId)}/ack`, {})
  return data
}

export async function listRagEvaluations(limit = 15) {
  const { data } = await apiClient.get('/api/monitoring/rag-evaluations', { params: { limit } })
  return data
}

export async function runRagEvaluation(payload) {
  const { data } = await apiClient.post('/api/monitoring/rag-evaluations/run', payload)
  return data
}

export async function getSecurityAudits(params = {}) {
  const { data } = await apiClient.get('/api/security/audits', { params })
  return data
}
