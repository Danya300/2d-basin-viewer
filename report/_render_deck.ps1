param(
  [Parameter(Mandatory=$true)][string]$Pptx,
  [Parameter(Mandatory=$true)][string]$OutDir
)
$ErrorActionPreference = "Stop"
if (!(Test-Path $OutDir)) { New-Item -ItemType Directory -Path $OutDir | Out-Null }
$Pptx = (Resolve-Path $Pptx).Path
$OutDir = (Resolve-Path $OutDir).Path
$tmp = Join-Path $env:TEMP ("lo_" + [guid]::NewGuid().ToString("N"))
$null = Start-Process -FilePath "C:\Program Files\LibreOffice\program\soffice.exe" `
  -ArgumentList @("--headless", "--norestore", "-env:UserInstallation=file:///$($tmp -replace '\\','/')",
                  "--convert-to", "pdf", "--outdir", $OutDir, $Pptx) `
  -Wait -PassThru -NoNewWindow
$pdf = Join-Path $OutDir ([System.IO.Path]::GetFileNameWithoutExtension($Pptx) + ".pdf")
if (!(Test-Path $pdf)) { throw "PDF не создан" }
python "C:\Users\Dan\Downloads\hakaton\report\_pdf2png.py" $pdf $OutDir
