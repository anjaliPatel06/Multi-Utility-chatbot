import { createContext, useContext, useEffect, useState } from 'react'
import { getApiBaseUrl, setApiBaseUrl } from '../api/client'
import { listModels } from '../api/chatApi'

export const GROQ_MODELS_CATALOG = [
  'qwen/qwen3.8-27b',
  'openai/gpt-oss-20b',
  'openai/gpt-oss-120b',
]

const SettingsContext = createContext(null)

export function SettingsProvider({ children }) {
  const [provider, setProvider] = useState('Groq')
  const [availableModels, setAvailableModels] = useState(GROQ_MODELS_CATALOG)
  const [selectedModel, setSelectedModelState] = useState(
    () => localStorage.getItem('ai_platform_model') || GROQ_MODELS_CATALOG[0]
  )
  const [apiBaseUrl, setApiBaseUrlState] = useState(() => getApiBaseUrl())
  const [uploadedDocs, setUploadedDocs] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem('ai_platform_uploaded_docs') || '[]')
    } catch {
      return []
    }
  })

  useEffect(() => {
    let active = true
    listModels()
      .then((res) => {
        if (!active) return
        if (res?.provider) setProvider(res.provider)
        if (Array.isArray(res?.models) && res.models.length > 0) {
          setAvailableModels(res.models)
        }
      })
      .catch(() => {
        // fallback before authentication
      })
    return () => {
      active = false
    }
  }, [])

  const setSelectedModel = (model) => {
    setSelectedModelState(model)
    localStorage.setItem('ai_platform_model', model)
  }

  const updateApiBaseUrl = (url) => {
    setApiBaseUrl(url)
    setApiBaseUrlState(getApiBaseUrl())
  }

  const recordUploadedDoc = (docMeta) => {
    setUploadedDocs((prev) => {
      const next = [docMeta, ...prev].slice(0, 30)
      sessionStorage.setItem('ai_platform_uploaded_docs', JSON.stringify(next))
      return next
    })
  }

  return (
    <SettingsContext.Provider
      value={{
        provider,
        availableModels,
        selectedModel,
        setSelectedModel,
        apiBaseUrl,
        updateApiBaseUrl,
        uploadedDocs,
        recordUploadedDoc,
      }}
    >
      {children}
    </SettingsContext.Provider>
  )
}

export function useSettings() {
  return useContext(SettingsContext)
}
