param(
    [Parameter(Mandatory=$true)][string]$TaskFile,
    [ValidateSet('plan','accept-edits')][string]$Mode = 'plan',
    [ValidateRange(15,3600)][int]$TimeoutSeconds = 120
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$task = (Resolve-Path -LiteralPath $TaskFile).Path
$cli = (Get-Command agy -ErrorAction Stop).Source
$receipts = Join-Path $repo 'outputs/agent_bridge'
New-Item -ItemType Directory -Force -Path $receipts | Out-Null
$lockPath = Join-Path $receipts 'dispatch.lock'
$lock = $null
$runId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0,8)
$reply = Join-Path $receipts ($runId + '.reply.txt')
$record = Join-Path $receipts ($runId + '.json')
$prompt = "Work in $repo. Read AGENTS.md, docs/AGENT_WORKFLOW.md, then $task. Complete only that task within the supplied mode. Return at most 250 words with task ID, status, changed paths, evidence, blockers, and next action. Save verbose logs locally and cite paths. Do not continue into another task."
# The non-interactive CLI cannot prompt for commands. Use a session-only,
# read-only Git allowlist; do not alter the user's global Antigravity settings.
$sessionSettings = '{"permissions":{"allow":["command(regex:git status.*)","command(regex:git rev-parse.*)","command(regex:git branch.*)"]}}'
try {
    $lock = [System.IO.File]::Open($lockPath, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    Push-Location $repo
    try {
        $before = (git rev-parse HEAD).Trim()
        & $cli --settings $sessionSettings --mode $Mode --print-timeout "$($TimeoutSeconds)s" --print $prompt 2>&1 | Tee-Object -FilePath $reply
        $code = $LASTEXITCODE
        $after = (git rev-parse HEAD).Trim()
        $replyText = if (Test-Path -LiteralPath $reply) { Get-Content -LiteralPath $reply -Raw } else { '' }
        $blocked = [string]::IsNullOrWhiteSpace($replyText) -or $replyText -match 'no output produced|auto-denied|headless mode cannot prompt'
        $status = if ($code -ne 0 -or $blocked) { 'BLOCKED' } else { 'NEEDS_REVIEW' }
        [ordered]@{status=$status; task_file=$task; task_sha256=(Get-FileHash -LiteralPath $task -Algorithm SHA256).Hash; mode=$Mode; head_before=$before; head_after=$after; exit_code=$code; reply=$reply; recorded_at=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -LiteralPath $record -Encoding utf8
        Write-Output "Receipt: $record"
        if ($status -eq 'BLOCKED') { throw "Antigravity blocked (exit $code). Inspect the receipt before retrying; partial work may exist." }
    } finally { Pop-Location }
} finally {
    if ($null -ne $lock) { $lock.Dispose(); Remove-Item -LiteralPath $lockPath }
}
