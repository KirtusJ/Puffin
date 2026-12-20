# Requires PowerShell 7.2 or newer. Invoke only with trusted tools.
param([Parameter(Mandatory)][string]$Emperor,
      [Parameter(Mandatory)][string]$Head,
      [Parameter(Mandatory)][string]$Work,
      [string]$Runner=(Join-Path $Emperor 'out/empfold.exe'))
. (Join-Path $PSScriptRoot 'common.ps1')
function Convert-Bits([uint32]$Bits) {
    [double][BitConverter]::ToSingle([BitConverter]::GetBytes($Bits),0)
}
$lines=& $Head $source $dir --row
if ($LASTEXITCODE -ne 0 -or $lines.Count -ne 34) { throw 'row export' }
$table=[ordered]@{}
foreach ($line in $lines) {
    if ($line -notmatch '^([0-9]+) ([0-9]+) (h[0-3]_[0-7]|cancel|half) ([0-9]+)$') { throw 'export format' }
    $key=$Matches[3]
    $codes=@([uint32]$Matches[1],[uint32]$Matches[2],[uint32]$Matches[4])
    if ($table.Contains($key)) { throw 'duplicate score' }
    $path=Join-Path $dir "$key.bin"
    $buf=[IO.File]::ReadAllBytes($path)
    if ($buf.Length -ne 256) { throw 'score length' }
    $sum=[bigint]0
    for ($j=0;$j -lt 256;$j+=8) {
        $sum+=(Get-SignedUnits ([BitConverter]::ToUInt32($buf,$j)))*(Get-SignedUnits ([BitConverter]::ToUInt32($buf,$j+4)))
    }
    $r=Invoke-Pairs $path 35669 32
    if ($r.exact -ne $sum) { throw 'wrong exact product' }
    $table[$key]=[ordered]@{exact=$r.bits;sequential=$codes[2];tree=$codes[0];fused=$codes[1]
        sha256=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()}
}
if ((Convert-Bits $table.cancel.exact) -ne 1 -or (Convert-Bits $table.half.exact) -ne 0.5 -or
    (Convert-Bits $table.cancel.sequential) -ge (Convert-Bits $table.half.sequential)) { throw 'rank control' }
$summary=[ordered]@{}
foreach ($method in 'exact','sequential','tree','fused') {
    $flips=0
    $mismatches=0
    $ties=0
    $heads=@()
    for ($h=0;$h -lt 4;$h++) {
        $values=@()
        $reference=@()
        for ($i=0;$i -lt 8;$i++) {
            $v=$table["h$($h)_$i"]
            if ($v[$method] -ne $v.exact) { $mismatches++ }
            $values+=Convert-Bits $v[$method]
            $reference+=Convert-Bits $v.exact
            for ($j=0;$j -lt $i;$j++) {
                $a=[math]::Sign($values[$i]-$values[$j])
                $b=[math]::Sign($reference[$i]-$reference[$j])
                if ($a*$b -lt 0) { $flips++ }
                if (($a -eq 0) -ne ($b -eq 0)) { $ties++ }
            }
        }
        $max=($values | Measure-Object -Maximum).Maximum
        $exp=@($values|ForEach-Object { [math]::Exp(($_-$max)/[math]::Sqrt(32.0)) })
        $total=($exp|Measure-Object -Sum).Sum
        $heads+=,@($exp|ForEach-Object { $_/$total })
    }
    $summary[$method]=[ordered]@{different_codes=$mismatches;reversals=$flips;changed_ties=$ties;attention=$heads}
}
[ordered]@{ids=@(256,84,260,394,419,849,884,265);scores=$table;methods=$summary} | ConvertTo-Json -Depth 8
