import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Database, FileText, Play, Search, ShieldAlert, Upload } from 'lucide-react'
import toast from 'react-hot-toast'
import { startAgentTask } from '../api/agentsApi'
import { extractApiError } from '../api/client'
import { uploadDocumentFile } from '../api/filesApi'
import { listRagEvaluations, runRagEvaluation } from '../api/monitoringApi'
import { useAuth } from '../context/AuthContext'
import { useSettings } from '../context/SettingsContext'
import MarkdownMessage from '../components/common/MarkdownMessage'
import StatusBadge from '../components/common/StatusBadge'
import { EmptyState, ErrorBanner, MissingApiNotice } from '../components/common/StateFeedback'

export default function KnowledgeBasePage() {
  const { isAuthenticated, isAdmin } = useAuth()
  const { uploadedDocs, recordUploadedDoc, selectedModel } = useSettings()
  const [threadId, setThreadId] = useState('kb-default')
  const [uploading, setUploading] = useState(false)
  const [uploadErr, setUploadErr] = useState('')
  const [ragQuery, setRagQuery] = useState('')
  const [searching, setSearching] = useState(false)
  const [ragAnswer, setRagAnswer] = useState(null)
  const [ragEvals, setRagEvals] = useState([])
  const [runningEval, setRunningEval] = useState(false)

  const fetchEvals = useCallback(async () => {
    if (!isAuthenticated || !isAdmin) return
    try {
      const res = await listRagEvaluations(10)
      setRagEvals(res?.runs || [])
    } catch {
      // handled gracefully
    }
  }, [isAuthenticated, isAdmin])

  useEffect(() => {
    fetchEvals()
  }, [fetchEvals])

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    if (!file) return
    setUploadErr('')
    setUploading(true)
    try {
      const res = await uploadDocumentFile(file, threadId.trim() || 'kb-default')
      const meta = {
        ...(res?.uploaded || {}),
        thread_id: res?.thread_id || threadId,
        uploadedAt: new Date().toISOString(),
      }
      recordUploadedDoc(meta)
      toast.success(`Indexed ${meta.filename || file.name}`)
    } catch (err) {
      const msg = extractApiError(err, 'Document upload failed')
      setUploadErr(msg)
      toast.error(msg)
    } finally {
      setUploading(false)
    }
  }

  const handleRagSearch = async (e) => {
    e.preventDefault()
    if (!ragQuery.trim() || searching) return
    setSearching(true)
    try {
      const res = await startAgentTask({
        query: `Using the uploaded document in this thread, answer: ${ragQuery.trim()}`,
        threadId: threadId.trim() || 'kb-default',
        modelName: selectedModel,
        runAsync: false,
      })
      setRagAnswer(res)
    } catch (err) {
      toast.error(extractApiError(err, 'RAG retrieval failed'))
    } finally {
      setSearching(false)
    }
  }

  const handleRunEval = async () => {
    setRunningEval(true)
    try {
      await runRagEvaluation({ config_name: 'hybrid_self_rag_react', enable_reranker: true })
      toast.success('RAG benchmark evaluation completed')
      fetchEvals()
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to run RAG benchmark'))
    } finally {
      setRunningEval(false)
    }
  }

  if (!isAuthenticated) {
    return (
      <EmptyState
        icon={ShieldAlert}
        title="Sign in required for Knowledge Base"
        description="Uploading documents to POST /api/files/upload requires authentication."
        action={
          <Link to="/login" className="gradient-pill rounded-xl px-4 py-2 text-xs font-semibold text-white">
            Sign In
          </Link>
        }
      />
    )
  }

  return (
    <div className="space-y-6">
      <MissingApiNotice
        title="Standalone Document Listing & Direct Chunk Search APIs Missing"
        endpointHint="GET /api/threads/{thread_id}/documents · POST /api/rag/search"
        description="Backend supports real ingestion via POST /api/files/upload, but does not expose an endpoint to list previously indexed PDFs or return raw vector chunks without running an agent task. Queries below execute against POST /agents/tasks on the selected thread."
      />

      {/* Upload & Indexed Documents */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="glass-panel p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Upload className="h-4 w-4 text-purple-500" />
            Upload & Index Document (`POST /api/files/upload`)
          </h3>
          <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
            Supports PDF (FAISS + BM25 hybrid index) and CSV/XLSX datasets bound to a thread.
          </p>

          <div className="mt-4 space-y-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-700 dark:text-slate-300">
                Target Thread ID
              </label>
              <input
                type="text"
                value={threadId}
                onChange={(e) => setThreadId(e.target.value)}
                className="w-full rounded-xl border border-slate-200 bg-white px-3 py-2 font-mono text-xs outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
              />
            </div>

            {uploadErr && <ErrorBanner message={uploadErr} />}

            <label className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-purple-500/40 bg-purple-500/5 px-4 py-7 text-center transition hover:bg-purple-500/10">
              <Upload className="mb-2 h-6 w-6 text-purple-500" />
              <span className="text-xs font-semibold text-slate-900 dark:text-white">
                {uploading ? 'Processing & indexing chunks...' : 'Click to upload PDF, CSV, or Excel'}
              </span>
              <span className="mt-1 text-[11px] text-slate-500 dark:text-slate-400">
                Validated server-side for MIME, magic bytes & size limits
              </span>
              <input
                type="file"
                accept=".pdf,.csv,.xlsx,.xls"
                disabled={uploading}
                onChange={handleFileChange}
                className="hidden"
              />
            </label>
          </div>
        </div>

        <div className="glass-panel p-5">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Database className="h-4 w-4 text-purple-500" />
            Documents Uploaded This Session ({uploadedDocs.length})
          </h3>
          {uploadedDocs.length === 0 ? (
            <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">
              No files uploaded in this browser session yet.
            </p>
          ) : (
            <div className="mt-4 max-h-64 space-y-2.5 overflow-y-auto">
              {uploadedDocs.map((doc, idx) => (
                <div
                  key={`${doc.filename}-${idx}`}
                  className="flex items-center justify-between rounded-xl border border-slate-200/80 bg-slate-50/80 px-3.5 py-2.5 dark:border-white/[0.06] dark:bg-white/[0.02]"
                >
                  <div className="min-w-0">
                    <p className="flex items-center gap-1.5 truncate text-xs font-semibold text-slate-900 dark:text-white">
                      <FileText className="h-3.5 w-3.5 text-purple-500" />
                      {doc.filename}
                    </p>
                    <p className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                      thread: {doc.thread_id} ·{' '}
                      {doc.chunks != null
                        ? `${doc.chunks} chunks (${doc.documents} pages)`
                        : `${doc.rows} rows × ${doc.columns} cols`}
                    </p>
                  </div>
                  <StatusBadge label="Indexed" tone="success" dot />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* RAG Query Interface */}
      <div className="glass-panel p-5">
        <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
          <Search className="h-4 w-4 text-purple-500" />
          RAG Retrieval Query (Thread `{threadId}`)
        </h3>
        <form onSubmit={handleRagSearch} className="mt-3 flex flex-col gap-2.5 sm:flex-row">
          <input
            type="text"
            value={ragQuery}
            onChange={(e) => setRagQuery(e.target.value)}
            placeholder="Ask a question grounded in your uploaded document..."
            className="flex-1 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm outline-none focus:border-purple-500 dark:border-white/10 dark:bg-obsidian-950/70 dark:text-white"
          />
          <button
            type="submit"
            disabled={searching || !ragQuery.trim()}
            className="gradient-pill inline-flex items-center justify-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-white shadow-glow disabled:opacity-50"
          >
            <Search className="h-3.5 w-3.5" />
            {searching ? 'Searching...' : 'Query RAG'}
          </button>
        </form>

        {ragAnswer && (
          <div className="mt-4 rounded-xl border border-slate-200/80 bg-slate-50/80 p-4 dark:border-white/10 dark:bg-obsidian-900/70">
            <MarkdownMessage content={ragAnswer.final_result || ragAnswer.error || 'No answer returned.'} />
            {ragAnswer.agent_results?.length > 0 && (
              <div className="mt-3 flex flex-wrap gap-2 border-t border-slate-200 pt-2.5 text-xs dark:border-white/10">
                {ragAnswer.agent_results.map((ar, i) => (
                  <StatusBadge
                    key={i}
                    label={`${ar.agent_name}: ${ar.sources_count || 0} source(s)`}
                    tone={ar.sources_count > 0 ? 'success' : 'neutral'}
                  />
                ))}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Admin RAG Benchmarks */}
      {isAdmin && (
        <div className="glass-panel p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
              Admin RAG Benchmark Evaluations
            </h3>
            <button
              type="button"
              disabled={runningEval}
              onClick={handleRunEval}
              className="gradient-pill inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-semibold text-white"
            >
              <Play className="h-3.5 w-3.5" />
              {runningEval ? 'Running Benchmark...' : 'Run Benchmark'}
            </button>
          </div>
          {ragEvals.length === 0 ? (
            <p className="text-xs text-slate-500 dark:text-slate-400">No RAG evaluation runs stored.</p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500 dark:border-white/10 dark:text-slate-400">
                    <th className="py-2 pr-3 font-medium">Config</th>
                    <th className="py-2 pr-3 font-medium">Faithfulness</th>
                    <th className="py-2 pr-3 font-medium">Relevancy</th>
                    <th className="py-2 pr-3 font-medium">Precision</th>
                    <th className="py-2 font-medium">Hallucination</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200/70 dark:divide-white/[0.06]">
                  {ragEvals.map((r) => (
                    <tr key={r.eval_id}>
                      <td className="py-2 pr-3 font-mono">{r.config_name}</td>
                      <td className="py-2 pr-3">{(Number(r.faithfulness || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-3">{(Number(r.answer_relevancy || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2 pr-3">{(Number(r.context_precision || 0) * 100).toFixed(1)}%</td>
                      <td className="py-2">{(Number(r.hallucination_rate || 0) * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  )
}
