import { useState } from 'react'
import { useApp } from './hooks/useApp'
import { ThreadSidebar } from './components/ThreadSidebar'
import { RunStatusBar } from './components/RunStatusBar'
import { ChatView } from './components/ChatView'
import { Composer } from './components/Composer'
import { ModelManager } from './components/ModelManager'
import { SettingsPanel } from './components/SettingsPanel'
import { UsagePanel } from './components/UsagePanel'
import { activeRun, type RunView } from './state/reducer'
import { latestContextTokens } from './lib/contextUsage'

type AppView = 'chat' | 'models' | 'settings' | 'usage'

export default function App() {
  const {
    state,
    threadState,
    selectThread,
    newThread,
    createProject,
    pickFolder,
    deleteProject,
    deleteThread,
    submitTask,
    taskQueues,
    removeQueuedTask,
    clearTaskQueue,
    submitApproval,
    cancelActiveRun,
    dismissBanner,
    modelData,
    refreshModels,
    saveModel,
    removeModel,
    activateModel,
    testModel,
    settingsData,
    updateSettings,
    refreshSettings,
    usageData,
    refreshUsage,
  } = useApp()
  const [view, setView] = useState<AppView>('chat')

  const lastRun: RunView | null = threadState !== null ? threadState.runs[threadState.runs.length - 1] ?? null : null
  const live = threadState !== null ? activeRun(threadState) : null
  const shown = live ?? lastRun
  const busy = live !== null

  return (
    <div className="app">
      <ThreadSidebar
        threads={state.threads}
        activeThreadId={state.activeThreadId}
        online={state.serverOnline}
        onSelect={(threadId) => { setView('chat'); selectThread(threadId) }}
        onNew={async (workspace) => {
          const created = await newThread(workspace)
          if (created) setView('chat')
          return created
        }}
        onCreateProject={async (name, parentPath) => {
          const created = await createProject(name, parentPath)
          if (created) setView('chat')
          return created
        }}
        onPickFolder={pickFolder}
        onDeleteProject={deleteProject}
        onDelete={deleteThread}
        onOpenModels={() => setView('models')}
        onOpenSettings={() => setView('settings')}
        onOpenUsage={() => setView('usage')}
      />
      <main className="chat">
        {state.banner !== null && (
          <div className={`banner ${state.banner.tone}`}>
            <span>{state.banner.text}</span>
            <button className="btn ghost small" onClick={dismissBanner}>关闭</button>
          </div>
        )}

        {view === 'models' && (
          <ModelManager
            data={modelData}
            onClose={() => setView('chat')}
            onRefresh={refreshModels}
            onSave={saveModel}
            onRemove={removeModel}
            onActivate={activateModel}
            onTest={testModel}
          />
        )}
        {view === 'settings' && (
          <SettingsPanel
            data={settingsData}
            onClose={() => setView('chat')}
            onSave={updateSettings}
            onRefresh={refreshSettings}
            onPickFolder={pickFolder}
            onOpenModels={() => setView('models')}
          />
        )}
        {view === 'usage' && <UsagePanel data={usageData} onClose={() => setView('chat')} onRefresh={refreshUsage} />}

        {view === 'chat' && (threadState !== null ? (
          <>
            <RunStatusBar
              run={shown}
              connection={state.connection}
              title={state.threads.find((thread) => thread.thread_id === threadState.threadId)?.title ?? '新会话'}
            />
            <ChatView key={threadState.threadId} state={threadState} onSubmitApproval={submitApproval} />
            <Composer
              busy={busy}
              canSend={state.serverOnline !== false}
              defaultMode={settingsData?.settings.permission_mode ?? 'default'}
              modelProfiles={modelData?.models ?? []}
              activeProfileId={modelData?.active ?? null}
              model={shown?.model ?? settingsData?.settings.model ?? null}
              contextTokens={threadState !== null ? latestContextTokens(threadState.events) : 0}
              queuedTasks={taskQueues[threadState.threadId] ?? []}
              onSend={submitTask}
              onCancel={cancelActiveRun}
              onManageModels={() => setView('models')}
              onRemoveQueued={(id) => removeQueuedTask(threadState.threadId, id)}
              onClearQueue={() => clearTaskQueue(threadState.threadId)}
            />
          </>
        ) : (
          <div className="empty-state">
            <h1>Alkaid</h1>
            <p>
              {state.serverOnline === false
                ? '后端未就绪：请先在仓库根目录运行 uv run python -m alkaid.server'
                : '点击项目旁的 + 创建项目，或在项目文件夹旁新建会话'}
            </p>
          </div>
        ))}
      </main>
    </div>
  )
}
