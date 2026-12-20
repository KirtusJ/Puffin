# Requires PowerShell 7.2 or newer. Invoke only with trusted tools.
param([Parameter(Mandatory)][string]$Emperor,
      [Parameter(Mandatory)][string]$Head,
      [Parameter(Mandatory)][string]$Work,
      [string]$Runner=(Join-Path $Emperor 'out/empfold.exe'))
. (Join-Path $PSScriptRoot 'common.ps1')
$raw=& $Head $source $dir
if ($LASTEXITCODE -ne 0 -or $raw.Count -ne 3) { throw "projection failed" }
$naive=@{}
foreach ($line in $raw) {
    if ($line -notmatch '^(projection|self|cross) ([0-9]+)$') { throw "bad head record" }
    $naive[$Matches[1]]=[long]$Matches[2]
}
$results=@()
foreach ($key in 'projection','self','cross') {
    $path=Join-Path $dir "$key.bin"
    $data=[IO.File]::ReadAllBytes($path)
    $count=if ($key -eq 'projection') {128} else {32}
    if ($data.Length -ne 8*$count) { throw 'length' }
    $credit=[long](17593*[math]::Ceiling($count/21)+483)
    $base=Invoke-Pairs $path $credit $count
    $sum=[bigint]0
    for ($j=0;$j -lt $data.Length;$j+=8) {
        $sum+=(Get-SignedUnits ([BitConverter]::ToUInt32($data,$j)))*(Get-SignedUnits ([BitConverter]::ToUInt32($data,$j+4)))
    }
    if ($sum -ne $base.exact) { throw "wrong accumulator" }
    $edge=Invoke-Pairs $path $base.steps $count
    if ($edge.exact -ne $sum) { throw 'exact credit' }
    Invoke-Pairs $path ($base.steps-1) $count 32
    $variant=Join-Path $dir 'variant.bin'
    foreach ($i in 0,7,31) {
        foreach ($side in 0,1) {
            $off=8*$i+4*$side
            $other=8*$i+4*(1-$side)
            $x=[long][BitConverter]::ToUInt32($data,$off)
            $y=Get-SignedUnits ([BitConverter]::ToUInt32($data,$other))
            $buf=$data.Clone()
            [BitConverter]::GetBytes([uint32]($x+1)).CopyTo($buf,$off)
            [IO.File]::WriteAllBytes($variant,$buf)
            $alt=Invoke-Pairs $variant $credit $count
            $delta=(Get-SignedUnits ($x+1))-(Get-SignedUnits $x)
            if (($alt.exact-$sum) -ne $delta*$y -or $delta*$y -eq 0) { throw 'bilinear difference' }
        }
    }
    $bad=$data.Clone()
    [BitConverter]::GetBytes([uint32]2143289344).CopyTo($bad,$data.Length-4)
    [IO.File]::WriteAllBytes($variant,$bad)
    Invoke-Pairs $variant $credit $count 37
    $results+=[ordered]@{name=$key;sha256=(Get-FileHash -LiteralPath $path).Hash.ToLowerInvariant()
        pairs=$count;steps=$base.steps;scaled_sum=[string]$sum;rounded=$base.bits;scalar=$naive[$key]
        encoding_distance=[math]::Abs($base.bits-$naive[$key]);derivatives=6}
}
$results | ConvertTo-Json
