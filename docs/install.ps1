# Installs Genesis Forge Studio on Windows, or updates it. In PowerShell:
#
#   irm https://docs.genesisforge.io/en/latest/install.ps1 | iex
#
# It installs uv if you don't have it (https://docs.astral.sh/uv/), and uses it to install the
# studio with its own Python, apart from any other. Then it adds the studio to your Start menu.
#
# To uninstall, run "uv tool uninstall genesis-forge-studio" and delete the shortcut.

function Install-GenesisForgeStudio {
    # Only for this function, since iex runs it in your own session. That's also why it uses
    # throw and not exit, which would close your window.
    $ErrorActionPreference = 'Stop'

    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') {
        throw "Genesis Forge Studio needs a PC with an Intel or AMD processor."
    }

    $found = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($found) {
        $uv = $found.Source
    } else {
        $folder = Join-Path $HOME '.local\bin'
        if ($env:XDG_BIN_HOME) { $folder = $env:XDG_BIN_HOME }
        if ($env:UV_INSTALL_DIR) { $folder = $env:UV_INSTALL_DIR }
        $uv = Join-Path $folder 'uv.exe'
        if (-not (Test-Path $uv)) {
            Write-Host "Installing uv, which installs the studio..."
            # In a PowerShell of its own, since uv's installer can exit
            powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        }
        if (-not (Test-Path $uv)) {
            throw "uv didn't install. Install it from https://docs.astral.sh/uv/, then run this again."
        }
    }
    $options = & $uv tool install --help | Out-String
    if (-not $options.Contains('--torch-backend')) {
        throw "Your uv is too old. Update it with ""uv self update"", or with what you installed it with, then run this again."
    }

    # Windows can't replace the files of a program that's running
    $toolFolder = Join-Path (& $uv tool dir) 'genesis-forge-studio\'
    $running = Get-Process | Where-Object {
        $_.Path -and $_.Path.StartsWith($toolFolder, [StringComparison]::OrdinalIgnoreCase)
    }
    if ($running) {
        throw "Genesis Forge Studio is in use. Quit it, and any AI assistant that's connected to it, then run this again."
    }

    Write-Host "Installing Genesis Forge Studio. It downloads PyTorch, so this can take a few minutes..."
    # auto picks the PyTorch that matches the computer's GPU. PyPI's only uses the CPU on Windows.
    & $uv tool install --upgrade --python 3.12 --torch-backend auto genesis-forge-studio
    if ($LASTEXITCODE -ne 0) {
        throw "Genesis Forge Studio didn't install. uv's error is above."
    }
    $binFolder = (& $uv tool dir --bin)
    $studio = Join-Path $binFolder 'gf-studio.exe'
    Write-Host ""
    Write-Host "Genesis Forge Studio is installed."

    $start = "Start it from the Start menu, or with: gf-studio"
    if (($env:PATH -split ';') -notcontains $binFolder) {
        & $uv tool update-shell
        $start = "Start it from the Start menu, or in a new terminal with: gf-studio"
        # The full path works even if uv couldn't add the folder to your PATH
        if ($LASTEXITCODE -ne 0) { $start = "Start it from the Start menu, or with: $studio" }
    }
    & $studio shortcut
    if ($LASTEXITCODE -ne 0) {
        throw "The studio is installed, but it couldn't be added to the Start menu. Its error is above."
    }
    Write-Host $start

    if ($env:CI -or [Console]::IsInputRedirected) { return }
    $answer = Read-Host "Open it now? [Y/n]"
    if ($answer -notmatch '^[Nn]') {
        & $studio shortcut --open
    }
}

Install-GenesisForgeStudio
