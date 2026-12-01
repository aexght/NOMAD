# Project Nomad Baseline Launcher Script (PowerShell)
# Launches Project Nomad using the baseline Nomad personality

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "         Launching Project Nomad (Baseline Stack)         " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -Path $RepoRoot
python -u run_nomad.py @args
