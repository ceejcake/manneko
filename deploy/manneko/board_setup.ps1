# One-time setup of the Bugs & suggestions board (the board tab; the Worker code is board.js).
#
#   .\deploy\manneko\board_setup.ps1
#   .\deploy\manneko\board_setup.ps1 -TurnstileSiteKey <site key> -TurnstileSecret <secret key>
#
# Creates the board's Cloudflare D1 database (manneko-board), adds it to wrangler.jsonc, and makes
# its tables (board.sql). Run it again any time: it skips what is already done. Then deploy as
# usual with deploy.ps1; until then the tab says the board isn't open yet.
#
# Moderating: the board's "Maker sign-in" takes the same key as the phone training page (the
# TRAIN_KEY secret). To give the board a key of its own: npx wrangler secret put BOARD_KEY
#
# Spam: posts are limited per visitor per hour and bots are caught by a hidden field. For a
# stronger check, make a free Turnstile widget in the Cloudflare dashboard (Turnstile > Add widget,
# hostname hyoseong.dev, mode Managed) and pass its two keys here; posting then needs it.
param([string]$TurnstileSiteKey = "", [string]$TurnstileSecret = "")
$ErrorActionPreference = "Stop"
$env:WRANGLER_HIDE_BANNER = "true"
$config = Join-Path $PSScriptRoot "wrangler.jsonc"

# Windows PowerShell treats anything wrangler writes to stderr (its warnings too) as an error under
# "Stop"; run it with "Continue" and judge it by its exit code instead.
function Invoke-Wrangler([scriptblock]$cmd) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $cmd 2>&1 | ForEach-Object { "$_" } } finally { $ErrorActionPreference = $old }
}

Push-Location $PSScriptRoot
try {
    $text = Get-Content $config -Raw
    if ($text -notmatch '"d1_databases"') {
        Write-Host "== Create the board database" -ForegroundColor Cyan
        $out = (Invoke-Wrangler { npx --yes wrangler@4 d1 create manneko-board } | Out-String)
        if ($LASTEXITCODE -ne 0 -and $out -notmatch "already exists") { Write-Host $out; throw "Creating the database failed." }
        $id = [regex]::Match($out, '[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}').Value
        if (-not $id) {
            # Made on an earlier run: look its id up.
            $list = (Invoke-Wrangler { npx --yes wrangler@4 d1 list --json } | Out-String) | ConvertFrom-Json
            $id = ($list | Where-Object { $_.name -eq "manneko-board" }).uuid
        }
        if (-not $id) { Write-Host $out; throw "Could not find the new database's id." }
        $block = @"
  "r2_buckets": [
    { "binding": "IMAGES", "bucket_name": "manneko" }
  ],
  // The Bugs & suggestions board (board.js, board.sql; made by board_setup.ps1).
  "d1_databases": [
    { "binding": "BOARD", "database_name": "manneko-board", "database_id": "$id" }
  ]
"@
        $old = [regex]::Match($text, '(?s)  "r2_buckets": \[.*?\n  \]')
        if (-not $old.Success) { throw "wrangler.jsonc does not look as expected; add the d1_databases binding by hand (id $id)." }
        $text = $text.Remove($old.Index, $old.Length).Insert($old.Index, $block)
        [IO.File]::WriteAllText($config, $text)
        Write-Host "Added database $id to wrangler.jsonc"
    } else {
        Write-Host "wrangler.jsonc already has the board database."
    }

    Write-Host "`n== Make the board's tables" -ForegroundColor Cyan
    Invoke-Wrangler { npx --yes wrangler@4 d1 execute manneko-board --remote --file board.sql --yes }
    if ($LASTEXITCODE -ne 0) { throw "Making the tables failed." }

    if ($TurnstileSiteKey -and $TurnstileSecret) {
        Write-Host "`n== Turn on the Turnstile spam check" -ForegroundColor Cyan
        Invoke-Wrangler { $TurnstileSiteKey | npx --yes wrangler@4 secret put TURNSTILE_SITEKEY }
        if ($LASTEXITCODE -ne 0) { throw "Saving the Turnstile site key failed." }
        Invoke-Wrangler { $TurnstileSecret | npx --yes wrangler@4 secret put TURNSTILE_SECRET }
        if ($LASTEXITCODE -ne 0) { throw "Saving the Turnstile secret failed." }
    }
    Write-Host "`nDone. Deploy with .\deploy\manneko\deploy.ps1 and the Bugs & suggestions tab opens."
} finally {
    Pop-Location
}
