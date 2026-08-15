$rawInput = [Console]::In.ReadToEnd()

if ([string]::IsNullOrWhiteSpace($rawInput)) {
    @{ hookSpecificOutput = @{ hookEventName = "PreToolUse"; permissionDecision = "allow" } } |
        ConvertTo-Json -Compress
    exit 0
}

try {
    $payload = $rawInput | ConvertFrom-Json -Depth 20
} catch {
    @{ hookSpecificOutput = @{ hookEventName = "PreToolUse"; permissionDecision = "allow" } } |
        ConvertTo-Json -Compress
    exit 0
}

$toolName = ""
if ($null -ne $payload.toolName) {
    $toolName = [string]$payload.toolName
}

$commandText = ""
if ($null -ne $payload.toolInput -and $null -ne $payload.toolInput.command) {
    $commandText = [string]$payload.toolInput.command
}

$normalizedCommand = $commandText.Trim().ToLowerInvariant()

$looksLikePythonRun = $toolName -eq "run_in_terminal" -and (
    $normalizedCommand -match '(^|[\s;|])python(\.exe)?\s+' -or
    $normalizedCommand -match '(^|[\s;|])py\s+'
)

$isCompileOnly = (
    $normalizedCommand -match '(^|[\s;|])python(\.exe)?\s+-m\s+py_compile\b' -or
    $normalizedCommand -match '(^|[\s;|])py\s+-m\s+py_compile\b'
)

if ($looksLikePythonRun -and -not $isCompileOnly) {
    @{
        hookSpecificOutput = @{
            hookEventName = "PreToolUse"
            permissionDecision = "ask"
            permissionDecisionReason = "Python script execution requires explicit user approval and should not run automatically after edits."
        }
    } | ConvertTo-Json -Compress
    exit 0
}

@{ hookSpecificOutput = @{ hookEventName = "PreToolUse"; permissionDecision = "allow" } } |
    ConvertTo-Json -Compress
exit 0