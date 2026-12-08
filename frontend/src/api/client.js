import axios from 'axios'

const TOKEN_STORAGE_KEY = 'ai_platform_access_token'
const API_URL_STORAGE_KEY = 'ai_platform_api_base_url'

export function getStoredAccessToken() {
  return sessionStorage.getItem(TOKEN_STORAGE_KEY) || ''
}

export function setStoredAccessToken(token) {
  if (token) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token)
  } else {
    sessionStorage.removeItem(TOKEN_STORAGE_KEY)
  }
}

export function getApiBaseUrl() {
  return (localStorage.getItem(API_URL_STORAGE_KEY) || '').trim().replace(/\/+$/, '')
}

export function setApiBaseUrl(url) {
  const clean = String(url || '').trim().replace(/\/+$/, '')
  if (clean) {
    localStorage.setItem(API_URL_STORAGE_KEY, clean)
  } else {
    localStorage.removeItem(API_URL_STORAGE_KEY)
  }
}

export function extractApiError(err, fallback = 'Request failed') {
  if (!err) return fallback
  const data = err?.response?.data
  if (data && typeof data === 'object' && data.error) {
    return String(data.error)
  }
  if (typeof data === 'string' && data.trim()) {
    return data.slice(0, 220)
  }
  return err.message || fallback
}

export const apiClient = axios.create({
  withCredentials: true,
  timeout: 65000,
})

apiClient.interceptors.request.use((config) => {
  const customBase = getApiBaseUrl()
  if (customBase) {
    config.baseURL = customBase
  }
  const token = getStoredAccessToken()
  if (token && !config.headers.Authorization) {
    config.headers.Authorization = `Bearer ${token}`
  }
  return config
})

let refreshPromise = null

apiClient.interceptors.response.use(
  (response) => response,
  async (error) => {
    const original = error?.config
    const status = error?.response?.status
    const url = String(original?.url || '')

    if (
      status === 401 &&
      original &&
      !original._retry &&
      !url.includes('/auth/login') &&
      !url.includes('/auth/register') &&
      !url.includes('/auth/refresh')
    ) {
      original._retry = true
      try {
        if (!refreshPromise) {
          refreshPromise = axios
            .post(
              `${getApiBaseUrl()}/auth/refresh`,
              {},
              { withCredentials: true, timeout: 10000 }
            )
            .finally(() => {
              refreshPromise = null
            })
        }
        const refreshRes = await refreshPromise
        const newTok = refreshRes?.data?.access_token
        if (newTok) {
          setStoredAccessToken(newTok)
          original.headers.Authorization = `Bearer ${newTok}`
        }
        return apiClient(original)
      } catch {
        setStoredAccessToken('')
        window.dispatchEvent(new CustomEvent('auth:session-expired'))
      }
    }
    return Promise.reject(error)
  }
)
