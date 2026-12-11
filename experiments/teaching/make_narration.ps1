$ErrorActionPreference='Stop'
$codeRoot=Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$audioDir=Join-Path $codeRoot '.cache\planning_video'
New-Item -ItemType Directory -Force $audioDir | Out-Null
$text=Get-Content -LiteralPath (Join-Path $PSScriptRoot 'assets\narration.txt') -Encoding UTF8 -Raw
$segments=$text -split '(?m)^---\s*\r?\n'
$voice=New-Object -ComObject SAPI.SpVoice
for($i=0;$i -lt $segments.Count;$i++){
 $stream=New-Object -ComObject SAPI.SpFileStream
 $stream.Open((Join-Path $audioDir ("narration_{0}.wav" -f $i)),3,$false)
 $voice.AudioOutputStream=$stream
 $null=$voice.Speak($segments[$i].Trim())
 $stream.Close()
}
Write-Output 'Narration audio generated. Run render_explainer.py next.'
