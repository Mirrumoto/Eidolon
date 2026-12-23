<#
.SYNOPSIS
    Runs Eidolon tests or the full pipeline from the repo against the installed C:\Eidolon runtime,
    handing VRAM off to ComfyUI by unloading models from the llama-server router first.

.DESCRIPTION
    -Mode pytest (default): runs `pytest tests\` from the repo with the installed venv's Python.
        Unit tests do not need GPU VRAM, so Qwen stays loaded unless -ForceUnload is passed.
    -Mode pipeline: unloads every model loaded in the llama-server router (freeing VRAM), then runs
        tools/run_pipeline_headless.py against the C:\Eidolon runtime, passing repo workflow JSONs
        directly (nothing is copied). Extra arguments go through -PipelineArgs.

    VRAM handoff steps:
      1. GET  http://127.0.0.1:8080/models          (warn and continue if the router is not running)
      2. POST http://127.0.0.1:8080/models/unload   for each loaded model, polling /models until
                                                     every model reports "unloaded" (30s timeout)
      3. Run the Eidolon command and report its exit code and output paths.
      4. With -StopComfyUI, after the run finishes (success or failure): POST
         http://127.0.0.1:<ComfyPort>/free {"unload_models": true, "free_memory": true} to ComfyUI,
         then stop the process listening on that port so the GPU returns to ~0 GB before Qwen
         reloads. This script does not launch ComfyUI itself; the switch stops whichever instance
         is listening on -ComfyPort (default 8188), whether started by this script's caller, the
         "Start ComfyUI" shortcut, or the desktop app.

    Qwen is NOT reloaded at the end: llama-server router mode reloads it lazily on the next request.

.EXAMPLE
    .\Run-EidolonTest.ps1
    .\Run-EidolonTest.ps1 -Mode pipeline -PipelineArgs @("--description", "a knight in polished armor")
    .\Run-EidolonTest.ps1 -ForceUnload
    .\Run-EidolonTest.ps1 -Mode pipeline -StopComfyUI
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("pytest", "pipeline")]
    [string]$Mode = "pytest",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PipelineArgs = @(),

    [switch]$ForceUnload,

    [string]$RouterUrl = "http://127.0.0.1:8080",

    [switch]$StopComfyUI,

    [int]$ComfyPort = 8188
)

$ErrorActionPreference = "Stop"

# -- environment ---------------------------------------------------------------
$RepoRoot  = $PSScriptRoot
$EidolonHome = "C:\Eidolon"
$PythonExe = Join-Path $EidolonHome "env\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) { throw "Installed runtime Python not found at $PythonExe" }
$env:EIDOLON_HOME = $EidolonHome
Set-Location $RepoRoot

# -- VRAM handoff --------------------------------------------------------------
function Get-RouterModels {
    try {
        return (Invoke-RestMethod -Uri "$RouterUrl/models" -TimeoutSec 5).data
    } catch {
        Write-Warning "llama-server router is not reachable at $RouterUrl - continuing without unloading. Start it with C:\LLM\Start-Qwen4-Router.ps1."
        return $null
    }
}

function Invoke-VramHandoff {
    $models = Get-RouterModels
    if ($null -eq $models) { return }

    # A missing status field means the router build predates load/unload support: treat it as loaded.
    $loaded = @($models | Where-Object { $_.status.value -ne "unloaded" })
    if ($loaded.Count -eq 0) {
        Write-Host "No models are loaded in the router; VRAM is already free."
        return
    }

    foreach ($m in $loaded) {
        Write-Host "Unloading '$($m.id)' from VRAM..."
        try {
            Invoke-RestMethod -Uri "$RouterUrl/models/unload" -Method Post -ContentType "application/json" `
                -Body (ConvertTo-Json @{ model = $m.id }) -TimeoutSec 30 | Out-Null
        } catch [System.Net.WebException] {
            # The router answers 400 "model is not running" when the model already left VRAM; that is fine.
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 400) {
                Write-Host "'$($m.id)' was already unloaded."
            } else {
                Write-Warning "POST /models/unload for '$($m.id)' failed: $($_.Exception.Message)"
            }
        }
    }

    $deadline = (Get-Date).AddSeconds(30)
    do {
        Start-Sleep -Seconds 1
        $current = Get-RouterModels
        if ($null -eq $current) { throw "Lost contact with the router while waiting for models to unload." }
        $stillLoaded = @($current | Where-Object { $_.status.value -ne "unloaded" })
    } while ($stillLoaded.Count -gt 0 -and (Get-Date) -lt $deadline)

    if ($stillLoaded.Count -gt 0) {
        throw "Models did not finish unloading within 30 seconds: $(($stillLoaded | ForEach-Object { $_.id }) -join ', ')"
    }
    Write-Host "VRAM handoff complete; all models are unloaded."
}

function Stop-ComfyUi {
    # Ask ComfyUI to unload its models and empty its cache first (best effort), then stop the
    # process: only exiting releases every byte, which is what returns the GPU to ~0 GB.
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:$ComfyPort/free" -Method Post -ContentType "application/json" `
            -Body '{"unload_models": true, "free_memory": true}' -TimeoutSec 30 | Out-Null
        Write-Host "ComfyUI: models unloaded and memory freed."
    } catch {
        Write-Warning "POST /free to ComfyUI failed: $($_.Exception.Message)"
    }

    $owners = @(Get-NetTCPConnection -LocalPort $ComfyPort -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if ($owners.Count -eq 0) {
        Write-Host "No process is listening on ComfyUI port $ComfyPort; nothing to stop."
        return
    }
    foreach ($procId in $owners) {
        $procName = (Get-Process -Id $procId -ErrorAction SilentlyContinue).ProcessName
        Write-Host "Stopping ComfyUI (PID $procId, $procName) ..."
        Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue
    }

    $deadline = (Get-Date).AddSeconds(15)
    while ((Get-Date) -lt $deadline) {
        $alive = @($owners | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
        if ($alive.Count -eq 0) {
            Write-Host "ComfyUI stopped; its VRAM should be back at ~0 GB."
            return
        }
        Start-Sleep -Milliseconds 500
    }
    Write-Warning "ComfyUI process(es) still alive after 15 seconds: $($owners -join ', ')"
}

# -- run -------------------------------------------------------------------------
try {
    if ($Mode -eq "pipeline") {
        Invoke-VramHandoff
        $runner = Join-Path $RepoRoot "tools\run_pipeline_headless.py"
        if (-not (Test-Path $runner)) { throw "Pipeline runner not found at $runner" }
        Write-Host "Running the Eidolon pipeline from $RepoRoot against $EidolonHome ..." -ForegroundColor Cyan
        & $PythonExe $runner @PipelineArgs
    } else {
        if ($ForceUnload) { Invoke-VramHandoff }
        Write-Host "Running pytest (tests\) with $PythonExe ..." -ForegroundColor Cyan
        & $PythonExe -m pytest tests\ @PipelineArgs
    }
} finally {
    # Teardown runs even when the run failed or was interrupted, so -StopComfyUI always gets a
    # chance to return the GPU to ~0 GB before Qwen reloads. None of its cmdlets touch $LASTEXITCODE.
    if ($StopComfyUI) { Stop-ComfyUi }
}

$code = $LASTEXITCODE
Write-Host "Eidolon $($Mode) finished with exit code $code."
exit $code