# -*- coding: utf-8 -*-
$ErrorActionPreference = "Continue"
$dir = "C:\deep seek\qwen2.5-1.5b\models\Qwen2.5-1.5B-Instruct"
$url = "https://www.modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/model.safetensors"
$total = 3087467144

Remove-Item "$dir\.cache" -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item "$dir\model.safetensors.lock" -Force -ErrorAction SilentlyContinue

$parts = 4
$chunk = [math]::Ceiling($total / $parts)
$jobs = @()
for ($i = 0; $i -lt $parts; $i++) {
    $start = $i * $chunk
    $end = [math]::Min($start + $chunk - 1, $total - 1)
    $out = Join-Path $dir ("part{0}.bin" -f $i)
    $jobs += Start-Job -ScriptBlock {
        param($u, $s, $e, $o)
        for ($try = 1; $try -le 5; $try++) {
            curl.exe -sL --retry 5 --retry-delay 2 --connect-timeout 30 -r "$s-$e" -o $o $u
            $expect = $e - $s + 1
            if ((Test-Path $o) -and ((Get-Item $o).Length -eq $expect)) { break }
            Start-Sleep -Seconds 3
        }
        [pscustomobject]@{ out = $o; len = (Get-Item $o -ErrorAction SilentlyContinue).Length; expect = ($e - $s + 1) }
    } -ArgumentList $url, $start, $end, $out
}
Write-Output "downloading with $parts parallel connections..."
$results = $jobs | Wait-Job | Receive-Job
$jobs | Remove-Job
$bad = $results | Where-Object { $_.len -ne $_.expect }
if ($bad) { Write-Output "CHUNK_INCOMPLETE:"; $bad | Format-Table -AutoSize; exit 1 }

$target = Join-Path $dir "model.safetensors"
cmd /c ("copy /b `"{0}`" + `"{1}`" + `"{2}`" + `"{3}`" `"{4}`"" -f (Join-Path $dir "part0.bin"), (Join-Path $dir "part1.bin"), (Join-Path $dir "part2.bin"), (Join-Path $dir "part3.bin"), $target) | Out-Null
Remove-Item (Join-Path $dir "part*.bin") -Force -ErrorAction SilentlyContinue

$len = (Get-Item $target).Length
$sha = (Get-FileHash $target -Algorithm SHA256).Hash.ToLower()
Write-Output "MERGED_SIZE=$len EXPECTED=$total"
Write-Output "SHA256=$sha"
if ($len -ne $total) { Write-Output "SIZE_MISMATCH"; exit 1 }
Write-Output "DOWNLOAD_OK"
