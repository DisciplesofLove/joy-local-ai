# Builds joy-engine.exe (Joy Local AI: llama.cpp + Vulkan) on Windows.
#
# Why a script: llama.cpp's Vulkan shader generator is a nested CMake project
# whose MSBuild paths overflow Windows' 260-character limit, so this uses Ninja
# from the Visual Studio Build Tools and a short target folder.
#
#   ./build.ps1                  release build in D:\jet (or ~\.jet)
#   ./build.ps1 -Cpu             without Vulkan (processor only)
#   ./build.ps1 -Test            run the tests
#   ./build.ps1 -CopyTo A,B      also copy joy-engine.exe into folders A and B
param([switch]$Cpu, [switch]$Debug, [switch]$Test, [string[]]$CopyTo = @())
$ErrorActionPreference = "Stop"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
    Where-Object { Test-Path "$_\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" } | Select-Object -First 1
if (-not $vs) { throw "Visual Studio C++ Build Tools with the CMake component are required." }

# The MSVC environment is loaded into this process, so it's put back afterwards
# (otherwise CARGO_TARGET_DIR would redirect later builds in the same shell).
$savedEnv = @{}
Get-ChildItem env: | ForEach-Object { $savedEnv[$_.Name] = $_.Value }
$code = 0
try {
$env:PATH = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer;$env:PATH"
$ErrorActionPreference = "Continue"
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
# Cargo reports progress on stderr; failures are checked through $LASTEXITCODE.
$env:PATH = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$env:PATH"
$env:CMAKE_GENERATOR = "Ninja"
# The llama.cpp build cache is several GB: keep it off C: when D: exists.
if (-not $env:JOY_ENGINE_TARGET) { $env:JOY_ENGINE_TARGET = if (Test-Path "D:\") { "D:\jet" } else { "$env:USERPROFILE\.jet" } }
$env:CARGO_TARGET_DIR = $env:JOY_ENGINE_TARGET

$cargoArgs = @($(if ($Test) { "test" } else { "build" }), "--manifest-path", "$PSScriptRoot\Cargo.toml")
if (-not $Debug) { $cargoArgs += "--release" }
if ($Cpu) { $cargoArgs += "--no-default-features" }
cargo @cargoArgs
$code = $LASTEXITCODE
if ($code -eq 0 -and -not $Test) {

$buildProfile = if ($Debug) { "debug" } else { "release" }
$exe = "$env:CARGO_TARGET_DIR\$buildProfile\joy-engine.exe"
Write-Host "Built $exe"
foreach ($dest in $CopyTo) {
    New-Item -ItemType Directory -Force $dest | Out-Null
    Copy-Item $exe $dest -Force
    Write-Host "joy-engine.exe copied to $dest"
}
}
} finally {
    Get-ChildItem env: | Where-Object { -not $savedEnv.ContainsKey($_.Name) } | ForEach-Object { Remove-Item "env:$($_.Name)" }
    foreach ($k in $savedEnv.Keys) { Set-Item "env:$k" $savedEnv[$k] }
}
exit $code
