import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AuthProvider } from './context/AuthContext'
import { SettingsProvider } from './context/SettingsContext'
import { ThemeProvider } from './context/ThemeContext'
import AppLayout from './components/layout/AppLayout'
import ApprovalCenterPage from './pages/ApprovalCenterPage'
import ChatPage from './pages/ChatPage'
import DashboardPage from './pages/DashboardPage'
import EmailAgentPage from './pages/EmailAgentPage'
import GuardrailsPage from './pages/GuardrailsPage'
import KnowledgeBasePage from './pages/KnowledgeBasePage'
import LoginPage from './pages/LoginPage'
import McpToolsPage from './pages/McpToolsPage'
import SettingsPage from './pages/SettingsPage'

export default function App() {
  return (
    <ThemeProvider>
      <SettingsProvider>
        <AuthProvider>
          <BrowserRouter>
            <Toaster
              position="top-right"
              toastOptions={{
                className:
                  '!rounded-xl !border !border-slate-200 dark:!border-white/10 !bg-white dark:!bg-obsidian-850 !text-slate-900 dark:!text-white !text-xs',
              }}
            />
            <Routes>
              <Route element={<AppLayout />}>
                <Route path="/" element={<DashboardPage />} />
                <Route path="/chat" element={<ChatPage />} />
                <Route path="/knowledge-base" element={<KnowledgeBasePage />} />
                <Route path="/mcp-tools" element={<McpToolsPage />} />
                <Route path="/email-agent" element={<EmailAgentPage />} />
                <Route path="/approvals" element={<ApprovalCenterPage />} />
                <Route path="/guardrails" element={<GuardrailsPage />} />
                <Route path="/settings" element={<SettingsPage />} />
                <Route path="/login" element={<LoginPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Route>
            </Routes>
          </BrowserRouter>
        </AuthProvider>
      </SettingsProvider>
    </ThemeProvider>
  )
}
