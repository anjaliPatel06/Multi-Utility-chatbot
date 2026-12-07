import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // clipboard unavailable
    }
  }

  return (
    <div className="my-2 overflow-hidden rounded-xl border border-slate-300/70 bg-slate-950 text-slate-100 dark:border-white/10">
      <div className="flex items-center justify-between border-b border-white/10 bg-white/5 px-3 py-1.5 text-[11px] text-slate-400">
        <span className="font-mono uppercase">{language || 'code'}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-slate-300 hover:bg-white/10"
        >
          {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre className="overflow-x-auto p-3 font-mono text-xs leading-relaxed text-purple-100">
        <code>{code}</code>
      </pre>
    </div>
  )
}

function renderInlineFormatting(text) {
  const parts = text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g)
  return parts.map((part, idx) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-xs text-purple-700 dark:bg-white/10 dark:text-purple-300"
        >
          {part.slice(1, -1)}
        </code>
      )
    }
    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-slate-900 dark:text-white">
          {part.slice(2, -2)}
        </strong>
      )
    }
    return <span key={idx}>{part}</span>
  })
}

export default function MarkdownMessage({ content }) {
  const raw = String(content || '')
  const segments = raw.split(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g)

  const nodes = []
  for (let i = 0; i < segments.length; i += 3) {
    const prose = segments[i]
    const lang = segments[i + 1]
    const code = segments[i + 2]

    if (prose) {
      const lines = prose.split('\n')
      nodes.push(
        <div key={`p-${i}`} className="space-y-1.5 text-sm leading-relaxed">
          {lines.map((line, lineIdx) => {
            const trimmed = line.trim()
            if (!trimmed) return <div key={lineIdx} className="h-1" />
            if (trimmed.startsWith('### ')) {
              return (
                <h4 key={lineIdx} className="pt-1 text-sm font-semibold text-slate-900 dark:text-white">
                  {renderInlineFormatting(trimmed.slice(4))}
                </h4>
              )
            }
            if (trimmed.startsWith('## ')) {
              return (
                <h3 key={lineIdx} className="pt-1 text-base font-semibold text-slate-900 dark:text-white">
                  {renderInlineFormatting(trimmed.slice(3))}
                </h3>
              )
            }
            if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
              return (
                <div key={lineIdx} className="flex gap-2 pl-1">
                  <span className="text-purple-500">•</span>
                  <span>{renderInlineFormatting(trimmed.slice(2))}</span>
                </div>
              )
            }
            return <p key={lineIdx}>{renderInlineFormatting(line)}</p>
          })}
        </div>
      )
    }
    if (typeof code === 'string') {
      nodes.push(<CodeBlock key={`c-${i}`} language={lang} code={code.replace(/\n$/, '')} />)
    }
  }

  return <div>{nodes}</div>
}
