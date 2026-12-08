import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import {
  Bot,
  Brain,
  CheckCircle2,
  Database,
  FileText,
  History,
  Layers,
  Paperclip,
  Plus,
  Send,
  ShieldAlert,
  Trash2,
  User,
  Wrench,
  X,
  XCircle,
} from 'lucide-react'
import toast from 'react-hot-toast'
import { cacheApprovalToken, listApprovals, submitApprovalDecision } from '../api/approvalsApi'
import {
  createThread,
  getThreadMessages,
  listThreads,
  streamChatMessage,
} from '../api/chatApi'
import { extractApiError } from '../api/client'
import { uploadDocumentFile } from '../api/filesApi'
import { createMemory, deleteMemory, listMemories } from '../api/memoryApi'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import MarkdownMessage from '../components/common/MarkdownMessage'
import StatusBadge from '../components/common/StatusBadge'
import { EmptyState } from '../components/common/StateFeedback'

export default function ChatPage() {
  const [searchParams, setSearchParams] = useSearchParams()
  const { isAuthenticated, user, refreshPendingCount } = useAuth()
  const { selectedModel, recordUploadedDoc } = useSettings()

  const [threads, setThreads] = useState([])
  const [activeThreadId, setActiveThreadId] = useState('')
  const [messages, setMessages] = useState([])
  const [attachedDoc, setAttachedDoc] = useState(null)
  const [attachedDataset, setAttachedDataset] = useState(null)

  const [prompt, setPrompt] = useState('')
  const [sending, setSending] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [pendingApproval, setPendingApproval] = useState(null)
  const [highConfirmChecked, setHighConfirmChecked] = useState(false)

  const [memories, setMemories] = useState([])
  const [memoryEnabled, setMemoryEnabled] = useState(true)
  const [newMemText, setNewMemText] = useState('')

  const [drawerMode, setDrawerMode] = useState(null) // 'threads' | 'memory' | null
  const fileInputRef = useRef(null)
  const messagesEndRef = useRef(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, sending, pendingApproval])

  const loadThreadHistory = useCallback(
    async (tid) => {
      if (!tid || !isAuthenticated) return
      try {
        const res = await getThreadMessages(tid)
        setMessages(res?.messages || [])
        setAttachedDoc(res?.document || null)
        setAttachedDataset(res?.dataset || null)
        setPendingApproval(res?.pending_approval || null)
        setHighConfirmChecked(false)
      } catch {
        setMessages([])
      }
    },
    [isAuthenticated]
  )

  const refreshThreadsAndMemories = useCallback(async () => {
    if (!isAuthenticated) return
    try {
      const [thrRes, memRes] = await Promise.all([listThreads(), listMemories()])
      const list = thrRes?.threads || []
      setThreads(list)
      setMemories(memRes?.memories || [])

      if (!activeThreadId) {
        if (list.length > 0) {
          setActiveThreadId(list[0].thread_id)
          await loadThreadHistory(list[0].thread_id)
        } else {
          const created = await createThread()
          setActiveThreadId(created.thread_id)
          setThreads([{ thread_id: created.thread_id, title: 'New Conversation' }])
          setMessages([])
        }
      }
    } catch {
      // handled in UI actions
    }
  }, [isAuthenticated, activeThreadId, loadThreadHistory])

  useEffect(() => {
    refreshThreadsAndMemories()
  }, [refreshThreadsAndMemories])

  const handleNewChat = useCallback(async () => {
    if (!isAuthenticated) return
    try {
      const created = await createThread()
      const newId = created.thread_id
      setActiveThreadId(newId)
      setMessages([])
      setAttachedDoc(null)
      setAttachedDataset(null)
      setPendingApproval(null)
      setDrawerMode(null)
      setThreads((prev) => [{ thread_id: newId, title: 'New Conversation' }, ...prev])
    } catch (err) {
      toast.error(extractApiError(err, 'Could not create new chat'))
    }
  }, [isAuthenticated])

  useEffect(() => {
    if (searchParams.get('new')) {
      handleNewChat()
      setSearchParams({}, { replace: true })
    }
  }, [searchParams, handleNewChat, setSearchParams])

  const handleSelectThread = async (tid) => {
    setActiveThreadId(tid)
    setDrawerMode(null)
    await loadThreadHistory(tid)
  }

  const handleUpload = async (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file || !activeThreadId) return
    setUploading(true)
    try {
      const res = await uploadDocumentFile(file, activeThreadId)
      const meta = res?.uploaded || {}
      recordUploadedDoc({ ...meta, thread_id: activeThreadId, uploadedAt: new Date().toISOString() })
      if (meta.chunks != null) setAttachedDoc(meta)
      else setAttachedDataset(meta)
      toast.success(`Indexed ${meta.filename || file.name}`)
    } catch (err) {
      toast.error(extractApiError(err, 'File upload failed'))
    } finally {
      setUploading(false)
    }
  }

  const handleSend = async (e) => {
    e.preventDefault()
    const clean = prompt.trim()
    if (!clean || sending || !activeThreadId) return

    setPrompt('')
    setSending(true)
    setHighConfirmChecked(false)

    setMessages((prev) => [
      ...prev,
      { role: 'user', content: clean },
      { role: 'assistant', content: '', streaming: true, tools: [], rag: null, mcp: null, agent: null },
    ])

    const patchLastAssistant = (updater) => {
      setMessages((prev) => {
        const next = [...prev]
        const idx = next.length - 1
        if (idx >= 0 && next[idx].role === 'assistant') {
          next[idx] = typeof updater === 'function' ? updater(next[idx]) : { ...next[idx], ...updater }
        }
        return next
      })
    }

    let receivedApproval = null
    try {
      await streamChatMessage(
        {
          message: clean,
          threadId: activeThreadId,
          modelName: selectedModel,
          memoryEnabled,
        },
        {
          on_route: ({ route }) => patchLastAssistant({ route }),
          on_memory: ({ memory_meta }) => patchLastAssistant({ memory_meta }),
          on_tool: (toolInfo) =>
            patchLastAssistant((prev) => ({
              ...prev,
              tools: [...(prev.tools || []), toolInfo],
            })),
          on_rag: (rag) => patchLastAssistant({ rag }),
          on_mcp: ({ meta }) => patchLastAssistant({ mcp: meta }),
          on_agent: ({ activity }) => patchLastAssistant({ agent: activity }),
          on_token: ({ text }) =>
            patchLastAssistant((prev) => ({
              ...prev,
              content: (prev.content || '') + (text || ''),
            })),
          on_interrupt: ({ pending_approval }) => {
            if (pending_approval) {
              receivedApproval = pending_approval
              cacheApprovalToken(pending_approval)
              setPendingApproval(pending_approval)
              refreshPendingCount()
            }
          },
          on_done: (doneData) => {
            patchLastAssistant((prev) => ({
              ...prev,
              streaming: false,
              content: prev.content || doneData?.answer || '',
              route: doneData?.route || prev.route,
            }))
            if (doneData?.pending_approval) {
              receivedApproval = doneData.pending_approval
              cacheApprovalToken(doneData.pending_approval)
              setPendingApproval(doneData.pending_approval)
              refreshPendingCount()
            }
          },
          on_error: ({ error }) => {
            toast.error(error || 'Streaming error')
            patchLastAssistant({
              streaming: false,
              role: 'error',
              content: error || 'Error generating response',
            })
          },
        }
      )
    } catch (err) {
      const errMsg = extractApiError(err, 'Failed to send message')
      toast.error(errMsg)
      patchLastAssistant({ streaming: false, role: 'error', content: errMsg })
    } finally {
      setSending(false)
      refreshThreadsAndMemories()
      if (!receivedApproval) {
        try {
          const appRes = await listApprovals({ status: 'PENDING', thread_id: activeThreadId })
          if ((appRes?.approvals || []).length > 0) {
            setPendingApproval(appRes.approvals[0])
          }
        } catch {
          // ignore
        }
      }
    }
  }

  const handleInlineDecision = async (decision) => {
    if (!pendingApproval) return
    try {
      const res = await submitApprovalDecision(pendingApproval.approval_id, decision, {
        autoResume: true,
        modelName: selectedModel,
        resumeToken: pendingApproval?.resume_token || '',
      })
      toast.success(`Action ${res?.approval?.status || decision}`)
      setPendingApproval(res?.pending_approval || null)
      setHighConfirmChecked(false)
      await refreshPendingCount()
      if (res?.assistant_message) {
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: res.assistant_message },
        ])
      } else {
        await loadThreadHistory(activeThreadId)
      }
    } catch (err) {
      toast.error(extractApiError(err, 'Approval decision failed'))
    }
  }

  const handleAddMemory = async (e) => {
    e.preventDefault()
    if (!newMemText.trim()) return
    try {
      await createMemory({ content: newMemText.trim(), memory_type: 'General Context' })
      setNewMemText('')
      toast.success('Memory saved')
      refreshThreadsAndMemories()
    } catch (err) {
      toast.error(extractApiError(err, 'Could not save memory'))
    }
  }

  if (!isAuthenticated) {
    return (
      <EmptyState
        icon={ShieldAlert}
        title="Sign in required for AI Chat"
        description="Authenticate so messages stream over /api/chat/stream with your private threads, RAG docs, MCP tools, and HITL approvals."
        action={
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        }
      />
    )
  }

  const isHighRisk = String(pendingApproval?.risk_level || '').toUpperCase() === 'HIGH'

  return (
    <div className="relative flex h-[calc(100vh-5.75rem)] flex-col overflow-hidden">
      {/* Compact ChatGPT-style Header Strip */}
      <div className="mb-3 flex shrink-0 flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setDrawerMode((m) => (m === 'threads' ? null : 'threads'))}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
              drawerMode === 'threads'
                ? 'border-[#C051CE]/50 bg-[#1B0E45]/60 text-white'
                : 'border-slate-200 bg-white text-slate-700 hover:border-[#6338AC]/50 dark:border-white/10 dark:bg-[#04031A]/80 dark:text-slate-200'
            }`}
          >
            <History className="h-3.5 w-3.5 text-[#E47AC6]" />
            Threads ({threads.length})
          </button>

          <button
            type="button"
            onClick={() => setDrawerMode((m) => (m === 'memory' ? null : 'memory'))}
            className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
              drawerMode === 'memory'
                ? 'border-[#C051CE]/50 bg-[#1B0E45]/60 text-white'
                : 'border-slate-200 bg-white text-slate-700 hover:border-[#6338AC]/50 dark:border-white/10 dark:bg-[#04031A]/80 dark:text-slate-200'
            }`}
          >
            <Brain className="h-3.5 w-3.5 text-[#C051CE]" />
            Memory ({memories.length})
          </button>

          <button
            type="button"
            onClick={handleNewChat}
            className="gradient-pill inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-semibold text-white"
          >
            <Plus className="h-3.5 w-3.5" />
            New Chat
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-[11px]">
          {attachedDoc && (
            <StatusBadge label={`PDF: ${attachedDoc.filename}`} tone="brand" dot />
          )}
          {attachedDataset && (
            <StatusBadge label={`Data: ${attachedDataset.filename}`} tone="success" dot />
          )}
          <span className="hidden font-mono text-slate-400 sm:inline">
            {activeThreadId ? activeThreadId.slice(0, 12) : ''}
          </span>
        </div>
      </div>

      {/* Full-Width Centered ChatGPT Conversation Stage */}
      <div className="mx-auto flex min-h-0 w-full max-w-4xl flex-1 flex-col overflow-hidden">
        {/* Messages Scroll Area */}
        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto px-1 pb-4">
          {messages.length === 0 && (
            <div className="flex h-full min-h-[280px] flex-col items-center justify-center text-center">
              <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white sm:text-3xl">
                Synchronized{user?.user_id ? ', ' : ''}
                {user?.user_id && <span className="gradient-text">{user.user_id}</span>}
              </h2>
              <p className="mt-2 max-w-lg text-xs text-slate-500 dark:text-slate-400 sm:text-sm">
                Full LangGraph Router active: General Chat, PDF Self-RAG, Web Search, Calculator, Live Stock Prices, Email & Utility MCP Tools, and HITL Approval.
              </p>
            </div>
          )}

          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              {m.role !== 'user' && (
                <div className="gradient-pill mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl text-white">
                  <Bot className="h-4 w-4" />
                </div>
              )}

              <div
                className={`max-w-[85%] rounded-2xl px-4 py-3 ${
                  m.role === 'user'
                    ? 'gradient-pill text-sm text-white'
                    : m.role === 'error'
                      ? 'border border-rose-500/35 bg-rose-500/10 text-sm text-rose-700 dark:text-rose-200'
                      : 'glass-panel text-slate-800 dark:text-slate-100'
                }`}
              >
                {m.role === 'user' ? (
                  <p className="whitespace-pre-wrap text-sm">{m.content}</p>
                ) : m.streaming && !m.content ? (
                  <span className="inline-flex items-center gap-2 text-xs text-slate-400">
                    <span className="h-2 w-2 animate-pulse rounded-full bg-[#E47AC6]" />
                    Thinking & routing...
                  </span>
                ) : (
                  <MarkdownMessage content={m.content} />
                )}

                {/* Route, Tool & Trace Metadata */}
                {m.role !== 'user' && (m.route || m.tools?.length > 0 || m.mcp || m.rag?.citations?.length > 0 || m.agent?.selected_agents?.length > 0) && (
                  <div className="mt-3 space-y-2 border-t border-slate-200/70 pt-2.5 text-[11px] dark:border-white/10">
                    <div className="flex flex-wrap items-center gap-2">
                      {m.route && <StatusBadge label={m.route} tone="brand" />}
                      {m.tools?.map((t, tIdx) => (
                        <span
                          key={tIdx}
                          className="inline-flex items-center gap-1 rounded-md border border-[#6338AC]/35 bg-[#1B0E45]/40 px-2 py-0.5 font-mono text-[#E47AC6]"
                        >
                          <Wrench className="h-3 w-3" />
                          {t.name}
                        </span>
                      ))}
                      {m.mcp?.tool_name && (
                        <StatusBadge
                          label={`MCP: ${m.mcp.tool_name} (${m.mcp.status})`}
                          tone={m.mcp.status}
                        />
                      )}
                      {m.agent?.selected_agents?.map((ag) => (
                        <span
                          key={ag}
                          className="inline-flex items-center gap-1 rounded-md border border-purple-500/25 bg-purple-500/10 px-2 py-0.5 font-mono text-purple-400"
                        >
                          <Layers className="h-3 w-3" /> {ag}
                        </span>
                      ))}
                    </div>

                    {m.rag?.citations?.length > 0 && (
                      <details className="rounded-xl border border-slate-200/70 px-3 py-2 dark:border-white/10">
                        <summary className="flex cursor-pointer items-center gap-1.5 font-medium text-purple-600 dark:text-[#E47AC6]">
                          <FileText className="h-3.5 w-3.5" />
                          Citation Sources ({m.rag.citations.length})
                        </summary>
                        <div className="mt-2 space-y-1.5">
                          {m.rag.citations.map((c, cIdx) => (
                            <div key={cIdx} className="text-[11px] text-slate-600 dark:text-slate-300">
                              <strong>[{c.ref}] {c.filename}</strong> (Page {c.page ?? 'N/A'})
                              {c.snippet && <p className="mt-0.5 text-slate-500 dark:text-slate-400">{c.snippet}</p>}
                            </div>
                          ))}
                        </div>
                      </details>
                    )}
                  </div>
                )}
              </div>

              {m.role === 'user' && (
                <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-xl border border-slate-200 bg-white text-slate-700 dark:border-white/10 dark:bg-[#16151E] dark:text-slate-200">
                  <User className="h-4 w-4" />
                </div>
              )}
            </div>
          ))}

          {/* Inline HITL Approval Card */}
          {pendingApproval && (
            <div className="glass-panel border-amber-500/40 bg-amber-500/5 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-amber-400" />
                  <span className="text-xs font-semibold text-amber-800 dark:text-amber-200">
                    Human-in-the-Loop Approval Required: `{pendingApproval.tool_name}`
                  </span>
                </div>
                <StatusBadge label={`${pendingApproval.risk_level} RISK`} tone={pendingApproval.risk_level} />
              </div>
              <p className="mt-1.5 text-xs text-slate-700 dark:text-slate-300">
                {pendingApproval.action_description}
              </p>
              <pre className="mt-2 max-h-40 overflow-auto rounded-xl bg-[#030215] p-3 font-mono text-xs text-purple-100">
                {JSON.stringify(pendingApproval.tool_arguments || {}, null, 2)}
              </pre>
              {isHighRisk && (
                <label className="mt-2.5 flex items-center gap-2 text-xs text-amber-700 dark:text-amber-300">
                  <input
                    type="checkbox"
                    checked={highConfirmChecked}
                    onChange={(e) => setHighConfirmChecked(e.target.checked)}
                  />
                  I confirm I have reviewed this HIGH RISK action and authorize execution.
                </label>
              )}
              <div className="mt-3 flex flex-wrap gap-2">
                <button
                  type="button"
                  disabled={isHighRisk && !highConfirmChecked}
                  onClick={() => handleInlineDecision('approve')}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-45"
                >
                  <CheckCircle2 className="h-3.5 w-3.5" /> Approve & Execute
                </button>
                <button
                  type="button"
                  onClick={() => handleInlineDecision('reject')}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-500"
                >
                  <XCircle className="h-3.5 w-3.5" /> Reject
                </button>
                <button
                  type="button"
                  onClick={() => handleInlineDecision('cancel')}
                  className="rounded-xl border border-slate-300 px-3 py-1.5 text-xs font-medium dark:border-white/15"
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Pinned ChatGPT-style Bottom Composer */}
        <form
          onSubmit={handleSend}
          className="shrink-0 rounded-2xl border border-slate-200 bg-white p-3 shadow-sm dark:border-[#6338AC]/40 dark:bg-[#04031A]/90 dark:shadow-glass"
        >
          <textarea
            rows={2}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                handleSend(e)
              }
            }}
            placeholder="Message AgentOS (send emails via MCP + HITL, ask about PDFs, search the web, calculate, analyze CSVs)..."
            className="w-full resize-none bg-transparent px-2 py-1 text-sm text-slate-900 placeholder-slate-400 outline-none dark:text-white"
          />
          <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2 dark:border-white/[0.06]">
            <div className="flex items-center gap-2">
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.csv,.xlsx,.xls"
                onChange={handleUpload}
                className="hidden"
              />
              <button
                type="button"
                disabled={uploading}
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 hover:border-[#C051CE]/50 dark:border-white/10 dark:text-slate-300"
              >
                <Paperclip className="h-3.5 w-3.5 text-[#E47AC6]" />
                {uploading ? 'Indexing...' : 'Attach PDF / CSV'}
              </button>
              <span className="hidden items-center gap-1 text-[11px] text-slate-400 sm:inline-flex">
                <Database className="h-3 w-3" /> {selectedModel}
              </span>
            </div>

            <button
              type="submit"
              disabled={sending || !prompt.trim()}
              className="gradient-pill inline-flex items-center gap-1.5 rounded-xl px-4 py-1.5 text-xs font-semibold text-white transition disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" />
              {sending ? 'Streaming...' : 'Send'}
            </button>
          </div>
        </form>
      </div>

      {/* Slide-Over Drawers for Threads & Long-Term Memory (keeps chat full-width) */}
      {drawerMode && (
        <div className="fixed inset-0 z-50 flex justify-end bg-[#030215]/60 backdrop-blur-sm">
          <div className="flex h-full w-80 max-w-full flex-col border-l border-slate-200 bg-white p-4 dark:border-white/10 dark:bg-[#16151E]">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                {drawerMode === 'threads' ? 'Past Conversations' : 'Long-Term Memory'}
              </h3>
              <button
                type="button"
                onClick={() => setDrawerMode(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-white/5 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {drawerMode === 'threads' ? (
              <div className="flex-1 space-y-1.5 overflow-y-auto">
                {threads.map((t) => (
                  <button
                    key={t.thread_id}
                    type="button"
                    onClick={() => handleSelectThread(t.thread_id)}
                    className={`flex w-full flex-col rounded-xl border px-3 py-2 text-left text-xs transition ${
                      t.thread_id === activeThreadId
                        ? 'nav-active-pill text-purple-700 dark:text-white'
                        : 'border-transparent text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-white/[0.04]'
                    }`}
                  >
                    <span className="truncate font-medium">{t.title || 'Conversation'}</span>
                    <span className="mt-0.5 font-mono text-[10px] text-slate-400">
                      {[
                        t.has_pdf ? `📄 ${t.doc_filename}` : null,
                        t.has_dataset ? `📊 ${t.dataset_filename}` : null,
                      ]
                        .filter(Boolean)
                        .join(' · ') || t.thread_id.slice(0, 14)}
                    </span>
                  </button>
                ))}
              </div>
            ) : (
              <div className="flex min-h-0 flex-1 flex-col gap-3">
                <label className="flex items-center justify-between rounded-xl border border-slate-200 px-3 py-2 text-xs dark:border-white/10">
                  <span>Use Long-Term Memory</span>
                  <input
                    type="checkbox"
                    checked={memoryEnabled}
                    onChange={(e) => setMemoryEnabled(e.target.checked)}
                  />
                </label>

                <form onSubmit={handleAddMemory} className="flex gap-1.5">
                  <input
                    type="text"
                    value={newMemText}
                    onChange={(e) => setNewMemText(e.target.value)}
                    placeholder="Add memory fact..."
                    className="min-w-0 flex-1 rounded-xl border border-slate-200 bg-white px-2.5 py-1.5 text-xs outline-none focus:border-[#C051CE] dark:border-white/10 dark:bg-[#04031A] dark:text-white"
                  />
                  <button type="submit" className="gradient-pill rounded-xl px-3 py-1.5 text-xs font-semibold text-white">
                    Save
                  </button>
                </form>

                <div className="flex-1 space-y-2 overflow-y-auto">
                  {memories.map((m) => (
                    <div
                      key={m.memory_id}
                      className="flex items-start justify-between gap-2 rounded-xl border border-slate-200/80 bg-slate-50 px-3 py-2 text-xs dark:border-white/10 dark:bg-[#04031A]/80"
                    >
                      <span className="text-slate-700 dark:text-slate-200">{m.content}</span>
                      <button
                        type="button"
                        onClick={async () => {
                          await deleteMemory(m.memory_id)
                          refreshThreadsAndMemories()
                        }}
                        className="text-slate-400 hover:text-rose-500"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
