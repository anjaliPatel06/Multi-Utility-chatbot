import { apiClient } from './client'

export async function listMcpServers() {
  const { data } = await apiClient.get('/mcp/servers')
  return data
}

export async function registerMcpServer(payload) {
  const { data } = await apiClient.post('/mcp/servers', payload)
  return data
}

export async function connectMcpServer(serverId, forceReconnect = true) {
  const { data } = await apiClient.post(`/mcp/servers/${encodeURIComponent(serverId)}/connect`, {
    force_reconnect: forceReconnect,
  })
  return data
}

export async function disconnectMcpServer(serverId) {
  const { data } = await apiClient.post(`/mcp/servers/${encodeURIComponent(serverId)}/disconnect`, {})
  return data
}

export async function removeMcpServer(serverId) {
  const { data } = await apiClient.delete(`/mcp/servers/${encodeURIComponent(serverId)}`)
  return data
}

export async function listMcpTools() {
  const { data } = await apiClient.get('/mcp/tools')
  return data
}

export async function refreshMcpTools() {
  const { data } = await apiClient.post('/mcp/tools/refresh', {})
  return data
}

export async function executeMcpTool({ toolName, args = {}, approvalId = '', timeoutS = null }) {
  const payload = {
    tool_name: toolName,
    arguments: args,
  }
  if (approvalId) payload.approval_id = approvalId
  if (timeoutS !== null) payload.timeout_s = timeoutS
  const { data } = await apiClient.post('/mcp/tools/execute', payload)
  return data
}
