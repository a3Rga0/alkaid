import { useMemo, useState } from 'react'
import { useApp } from './hooks/useApp'
import { ThreadSidebar } from './components/ThreadSidebar'
import { RunStatusBar } from './components/RunStatusBar'
import { ChatView } from './components/ChatView'
import { Composer } from './components/Composer'
import { ModelManager } from './components/ModelManager'
import { MemoryManager } from './components/MemoryManager'
import { PermissionManager } from './components/PermissionManager'
import { SettingsPanel } from './components/SettingsPanel'
import { UsagePanel } from './components/UsagePanel'
import { TaskPanel } from './components/TaskPanel'
import { WorktreePanel } from './components/WorktreePanel'
import { activeRun, type RunView } from './state/reducer'
import { latestContextUsage, reportedContextWindow } from './lib/contextUsage'
import { budgetStatusText } from './lib/budget'

type AppView = 'chat' | 'models' | 'settings' | 'usage' | 'permissions' | 'memory'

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
    steerTask,
    queuedItems,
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
    permissionsData,
    refreshPermissions,
    addRule,
    removeRule,
    removeRememberedEntry,
    memoryData,
    refreshMemory,
    saveMemory,
    removeMemory,
    purgeMemory,
    threadBudget,
    budgetBusy,
    saveThreadBudget,
    clearThreadBudget,
    worktreeData,
    worktreeProblem,
    worktreeBusy,
    createIsolation,
    mergeIsolation,
    discardIsolation,
    taskData,
    refreshTasks,
    onTasksTerminal,
    stopTask,
    fetchTaskOutput,
    restoreFromSnapshot,
  } = useApp()
  const [view, setView] = useState<AppView>('chat')

  const lastRun: RunView | null = threadState !== null ? threadState.runs[threadState.runs.length - 1] ?? null : null
  const live = threadState !== null ? activeRun(threadState) : null
  const shown = live ?? lastRun
  const busy = live !== null
  // 两个用量派生只读 events：按 events 引用缓存。每条 delta 之外的渲染
  // （banner、连接状态、任务/预算轮询等）不再全量扫描事件日志。
  const threadEvents = threadState?.events
  const contextUsage = useMemo(
    () => (threadEvents !== undefined ? latestContextUsage(threadEvents) : { tokens: 0, source: 'none' as const }),
    [threadEvents],
  )
  const reportedWindow = useMemo(
    () => (threadEvents !== undefined ? reportedContextWindow(threadEvents) : null),
    [threadEvents],
  )
  // The isolation chip reads the live binding view when the panel loaded
  // one, else the thread listing's additive badge fields (fresh from the
  // last threads refresh). Display only: switching isolation lives in the
  // WorktreePanel above the transcript.
  const activeThreadRow =
    state.threads.find((thread) => thread.thread_id === state.activeThreadId) ?? null
  const isolation =
    worktreeData !== null
      ? { branch: worktreeData.branch }
      : activeThreadRow?.worktree_status === 'active'
        ? { branch: activeThreadRow.worktree_branch ?? '' }
        : null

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
        onOpenPermissions={() => setView('permissions')}
        onOpenMemory={() => setView('memory')}
      />
      <main className="chat">
        {state.banner !== null && (
          <div className={`banner ${state.banner.tone}`}>
            <span>{state.banner.text}</span>
            {state.banner.action !== undefined && (
              <button
                className="btn ghost small"
                disabled={state.restoreBusy}
                onClick={() => state.banner?.action?.run()}
              >
                {state.banner.action.label}
              </button>
            )}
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
        {view === 'permissions' && (
          <PermissionManager
            data={permissionsData}
            onClose={() => setView('chat')}
            onRefresh={refreshPermissions}
            onAddRule={addRule}
            onRemoveRule={removeRule}
            onRemoveEntry={removeRememberedEntry}
          />
        )}
        {view === 'memory' && (
          <MemoryManager
            data={memoryData}
            settings={settingsData}
            workspaces={[...new Set(state.threads.map((thread) => thread.workspace))]}
            activeWorkspace={
              state.threads.find((thread) => thread.thread_id === state.activeThreadId)?.workspace ?? null
            }
            onClose={() => setView('chat')}
            onRefresh={refreshMemory}
            onSave={saveMemory}
            onRemove={removeMemory}
            onPurge={purgeMemory}
            onSaveSettings={updateSettings}
          />
        )}

        {view === 'chat' && (threadState !== null ? (
          <>
            <RunStatusBar
              run={shown}
              connection={state.connection}
              title={state.threads.find((thread) => thread.thread_id === threadState.threadId)?.title ?? '新会话'}
              budgetText={budgetStatusText(threadBudget?.effective ?? null, threadBudget?.spend ?? null)}
            />
            <WorktreePanel
              info={worktreeData}
              problem={worktreeProblem}
              busy={worktreeBusy}
              onCreate={createIsolation}
              onMerge={mergeIsolation}
              onDiscard={discardIsolation}
            />
            <TaskPanel
              tasks={taskData?.tasks ?? []}
              onRefresh={refreshTasks}
              onStop={stopTask}
              fetchOutput={fetchTaskOutput}
              onTasksTerminal={onTasksTerminal}
            />
            <ChatView
              key={threadState.threadId}
              state={threadState}
              onSubmitApproval={submitApproval}
              onRestoreSnapshot={restoreFromSnapshot}
              restoreBusy={state.restoreBusy}
              budget={threadBudget}
              budgetBusy={budgetBusy}
              onSaveBudget={saveThreadBudget}
              onClearBudget={clearThreadBudget}
            />
            <Composer
              busy={busy}
              threadId={threadState.threadId}
              canSend={state.serverOnline !== false}
              defaultMode={settingsData?.settings.permission_mode ?? 'default'}
              modelProfiles={modelData?.models ?? []}
              activeProfileId={modelData?.active ?? null}
              model={shown?.model ?? settingsData?.settings.model ?? null}
              contextUsage={contextUsage}
              reportedWindow={reportedWindow}
              queuedTasks={queuedItems}
              isolation={isolation}
              onSend={submitTask}
              onSteer={live !== null ? (text) => steerTask(live.runId, text) : undefined}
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
