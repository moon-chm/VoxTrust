# Control the background training run: status, pause, resume, stop.
#   pause  freezes the processes in place. Nothing is lost, but GPU memory stays in use.
#   stop   ends them. resume then restarts from the last checkpoint (saved every 50 rounds).
# -Fold 1..4 are the other ensemble members (default 0). Train one at a time.
param(
    [ValidateSet('status', 'pause', 'resume', 'stop')][string]$Action = 'status',
    [ValidateRange(0, 4)][int]$Fold = 0
)

$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$models = Join-Path $root 'models'
$log = Join-Path $models "train_fold$Fold.log"
$errorLog = Join-Path $models "train_fold$Fold.err.log"
$pidFile = Join-Path $models "train_fold$Fold.pid"
$pausedFile = Join-Path $models "train_fold$Fold.paused"
$epochs = 250

Add-Type -Namespace Win32 -Name Process -MemberDefinition @'
[DllImport("ntdll.dll")] public static extern int NtSuspendProcess(System.IntPtr handle);
[DllImport("ntdll.dll")] public static extern int NtResumeProcess(System.IntPtr handle);
'@

# The training process and everything it started. Empty if it is not running.
function Get-TrainingProcess {
    if (-not (Test-Path $pidFile)) { return @() }
    $rootId = [int](Get-Content $pidFile)
    $all = Get-CimInstance Win32_Process
    $first = $all | Where-Object { $_.ProcessId -eq $rootId -and $_.Name -like 'nnUNetv2_train*' }
    if (-not $first) { return @() }
    $found = @($first)
    $queue = @($first)
    while ($queue.Count) {
        $parent, $queue = $queue[0], @($queue | Select-Object -Skip 1)
        $children = @($all | Where-Object {
                $_.ParentProcessId -eq $parent.ProcessId -and $_.CreationDate -ge $parent.CreationDate
            })
        $found += $children
        $queue += $children
    }
    return $found
}

function Set-Suspended([bool]$Suspend) {
    foreach ($item in Get-TrainingProcess) {
        $process = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
        if (-not $process) { continue }
        if ($Suspend) { [void][Win32.Process]::NtSuspendProcess($process.Handle) }
        else { [void][Win32.Process]::NtResumeProcess($process.Handle) }
    }
}

function Start-Training {
    $env:nnUNet_raw = Join-Path $root 'data\nnunet\raw'
    $env:nnUNet_preprocessed = Join-Path $root 'data\nnunet\preprocessed'
    $env:nnUNet_results = Join-Path $models 'nnunet'
    $env:nnUNet_n_proc_DA = '6'
    $env:nnUNet_compile = 'f'
    $env:PYTHONUNBUFFERED = '1'
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    foreach ($file in $log, $errorLog) {
        if (Test-Path $file) { Move-Item $file "$file.$stamp" }
    }
    $process = Start-Process -FilePath (Join-Path $root '.venv\Scripts\nnUNetv2_train.exe') `
        -ArgumentList '501', '3d_fullres', "$Fold", '-tr', "nnUNetTrainer_${epochs}epochs", '--c' `
        -RedirectStandardOutput $log -RedirectStandardError $errorLog -WindowStyle Hidden -PassThru
    $process.Id | Set-Content $pidFile
}

$running = @(Get-TrainingProcess).Count -gt 0

switch ($Action) {
    'pause' {
        if (-not $running) { 'Training is not running.'; break }
        if (Test-Path $pausedFile) { 'Already paused.'; break }
        Set-Suspended $true
        New-Item $pausedFile -ItemType File | Out-Null
        'Paused. Resume with: train.ps1 resume'
    }
    'resume' {
        if ($running -and (Test-Path $pausedFile)) {
            Set-Suspended $false
            Remove-Item $pausedFile
            'Resumed where it was.'
        }
        elseif ($running) { 'Already running.' }
        else {
            if (Test-Path $pausedFile) { Remove-Item $pausedFile }
            Start-Training
            'Restarted from the last checkpoint (from the beginning if none was saved yet).'
        }
    }
    'stop' {
        if (-not $running) { 'Training is not running.'; break }
        foreach ($item in Get-TrainingProcess) {
            Stop-Process -Id $item.ProcessId -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path $pausedFile) { Remove-Item $pausedFile }
        'Stopped. Resume restarts from the last checkpoint.'
    }
    'status' {
        $state = if (-not $running) { 'not running' }
        elseif (Test-Path $pausedFile) { 'PAUSED' }
        else { 'running' }
        "State:    $state"
        # Earlier logs are kept on restart, so the latest epoch is in the newest one that has any.
        $lines = @()
        if (Test-Path $log) { $lines = @(Get-Content $log) }
        $epoch = $lines | Select-String 'Epoch (\d+)\s*$' | Select-Object -Last 1
        # Median of recent rounds, so one stalled by standby does not distort the estimate.
        $times = @($lines | Select-String 'Epoch time: ([\d.]+)' | Select-Object -Last 15 |
                ForEach-Object { [double]$_.Matches[0].Groups[1].Value } | Sort-Object)
        $dice = $lines | Select-String 'Pseudo dice' | Select-Object -Last 1
        if ($epoch) {
            $done = [int]$epoch.Matches[0].Groups[1].Value
            "Round:    $done of $epochs finished"
            if ($times.Count -and $state -eq 'running') {
                $seconds = $times[[math]::Floor($times.Count / 2)]
                "Finishes: about $((Get-Date).AddSeconds($seconds * ($epochs - $done)).ToString('dd MMM HH:mm'))"
            }
        }
        if ($dice) {
            $values = [regex]::Matches($dice.Line, 'float64\(([\d.]+)\)') |
                ForEach-Object { [math]::Round([double]$_.Groups[1].Value, 2) }
            if ($values.Count -eq 3) {
                "Dice:     LV $($values[0]), muscle $($values[1]), RV $($values[2])  (validation, early)"
            }
        }
        if ($lines | Select-String 'Training done') { 'Training has finished.' }
        if (-not $running -and (Test-Path $errorLog)) { Get-Content $errorLog -Tail 5 }
    }
}
