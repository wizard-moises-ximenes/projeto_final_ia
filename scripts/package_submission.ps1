param(
    [string]$OutputPath = "output\trabalho_final_ia.zip"
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Output = Join-Path $Root $OutputPath
$Stage = Join-Path $Root "output\submission_stage"
New-Item -ItemType Directory -Path (Join-Path $Root "output") -Force | Out-Null

$RequiredFiles = @(
    "relatorio\relatorio.pdf",
    "data\corpus.jsonl",
    "eval\queries.tsv",
    "eval\qrels.tsv",
    "runs\bm25.trec",
    "runs\dense.trec",
    "runs\hybrid_rrf.trec",
    "artifacts\dense_embeddings.npy",
    "artifacts\index_manifest.json",
    "README.md",
    "CHECKLIST.md",
    "requirements.txt",
    "LINKS.txt"
)

foreach ($Relative in $RequiredFiles) {
    $Full = Join-Path $Root $Relative
    if (-not (Test-Path -LiteralPath $Full)) {
        throw "Artefato obrigatorio ausente: $Relative"
    }
}

$Links = Get-Content -Raw (Join-Path $Root "LINKS.txt")
if ($Links -match "PREENCHER") {
    throw "LINKS.txt ainda contem campos PREENCHER."
}

Push-Location $Root
try {
    $Python = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Python)) {
        $Python = "python"
    }
    & $Python -m src.export_qrels
    & $Python eval/evaluate.py --qrels eval/qrels.tsv --runs runs/bm25.trec runs/dense.trec runs/hybrid_rrf.trec --k 10
    & $Python -m unittest discover -s tests -v
}
finally {
    Pop-Location
}

$ResolvedStageParent = (Resolve-Path (Join-Path $Root "output")).Path
if (-not $Stage.StartsWith($ResolvedStageParent, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Diretorio temporario fora de output: $Stage"
}
if (Test-Path -LiteralPath $Stage) {
    Remove-Item -LiteralPath $Stage -Recurse -Force
}
New-Item -ItemType Directory -Path $Stage | Out-Null

Copy-Item (Join-Path $Root "relatorio\relatorio.pdf") (Join-Path $Stage "relatorio.pdf")
foreach ($Directory in @("src", "config", "data", "eval", "runs", "results", "artifacts", "scripts", "tests")) {
    $Source = Join-Path $Root $Directory
    if (Test-Path -LiteralPath $Source) {
        Copy-Item -LiteralPath $Source -Destination $Stage -Recurse
    }
}
$CacheDirectories = Get-ChildItem -LiteralPath $Stage -Directory -Filter "__pycache__" -Recurse
foreach ($CacheDirectory in $CacheDirectories) {
    Remove-Item -LiteralPath $CacheDirectory.FullName -Recurse -Force
}
$ReportSource = Join-Path $Stage "relatorio"
New-Item -ItemType Directory -Path $ReportSource | Out-Null
foreach ($Pattern in @("*.tex", "*.bib", "*.sty", "*.bst", "README.md")) {
    Get-ChildItem -Path (Join-Path $Root "relatorio") -Filter $Pattern -File | Copy-Item -Destination $ReportSource
}
foreach ($File in @("README.md", "CHECKLIST.md", "requirements.txt", "LINKS.txt")) {
    Copy-Item (Join-Path $Root $File) $Stage
}

if (Test-Path -LiteralPath $Output) {
    Remove-Item -LiteralPath $Output -Force
}
Compress-Archive -Path (Join-Path $Stage "*") -DestinationPath $Output -CompressionLevel Optimal
Remove-Item -LiteralPath $Stage -Recurse -Force
Write-Host "Pacote criado: $Output"
