import { apiClient } from './client'

export async function startAgentTask({ query, threadId, modelName, runAsync = false }) {
  const payload = {
    query,
    run_async: runAsync,
  }
  if (threadId) payload.thread_id = threadId
  if (modelName) payload.model_name = modelName
  const { data } = await apiClient.post('/agents/tasks', payload)
  return data
}

export async function getAgentTaskStatus(taskId) {
  const { data } = await apiClient.get(`/agents/tasks/${encodeURIComponent(taskId)}`)
  return data
}

export async function getAgentTaskHistory(taskId) {
  const { data } = await apiClient.get(`/agents/tasks/${encodeURIComponent(taskId)}/history`)
  return data
}

export async function getAgentTaskResult(taskId) {
  const { data } = await apiClient.get(`/agents/tasks/${encodeURIComponent(taskId)}/result`)
  return data
}
