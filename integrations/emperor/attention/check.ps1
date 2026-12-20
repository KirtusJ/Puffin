# Requires PowerShell 7.2 or newer. Invoke only with trusted tools.
param([Parameter(Mandatory)][string]$Emperor,
      [Parameter(Mandatory)][string]$Head,
      [Parameter(Mandatory)][string]$Work,
      [string]$Runner=(Join-Path $Emperor 'out/empfold.exe'))
$ErrorActionPreference='Stop'
if (![BitConverter]::IsLittleEndian) { throw "little-endian host required" }
$source=Join-Path $PSScriptRoot '../../../transformer/checkpoints/span/direct.rbt'
$dot=Join-Path $Emperor 'science/dot32.emp'
$round=Join-Path $Emperor 'science/round32.emp'
function Confirm-File([string]$Path,[string]$Hash) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Hash) { throw "unexpected file $Path" }
}
Confirm-File $source '57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82'
Confirm-File $dot 'd1d420810e8e22cf69b6a475c62ba7f9ae757930689006f83bf862bca4dcb63b'
Confirm-File $round '92a0bf2311cadc2a8a31e758557552b23fb7cf6efb335d1fda951a358b2d3c38'
$dir=(New-Item -Path $Work -ItemType Directory).FullName
$raw=& $Head $source $dir
if ($LASTEXITCODE -ne 0 -or $raw.Count -ne 3) { throw "projection failed" }
$naive=@{}
foreach ($line in $raw) {
    if ($line -notmatch '^(projection|self|cross) ([0-9]+)$') { throw "bad head record" }
    $naive[$Matches[1]]=[long]$Matches[2]
}
function Get-SignedUnits([long]$Bits) {
    $e=($Bits -shr 23) -band 255
    if ($e -eq 255) { throw 'nonfinite' }
    $m=[bigint]($Bits -band 8388607)
    if ($e) { $m=($m+8388608) -shl ($e-1) }
    if ($Bits -ge 2147483648) { return -$m }
    return $m
}
function Invoke-Pairs([string]$Path,[long]$Credit,[int]$Count,[int]$Trap=0) {
    $line=& $Runner $dot $round $Path 8 $Credit
    $code=$LASTEXITCODE
    $r=$line | ConvertFrom-Json
    if ($Trap) {
        if ($code -ne 1 -or $r.status -ne $Trap -or $r.output -cne '' -or $r.value -cne '') { throw "unexpected trap $line" }
        return
    }
    if ($code -ne 0 -or $r.phase -ne 6 -or $r.status -ne 0 -or $r.accepted -ne 8*$Count -or
        $r.calls -ne (3+[math]::Ceiling($Count/21)) -or $r.output -notmatch '^[a-fA-F0-9]{160}$' -or
        $r.value -notmatch '^\d+$') { throw "fold failed $line" }
    $bytes=[Convert]::FromHexString($r.output)
    if ($bytes[74] -or $bytes[75] -or [BitConverter]::ToUInt32($bytes,76) -ne $Count) { throw "count/padding" }
    $s=[bigint]::new([byte[]]$bytes[0..73])
    $scalar=[long]$r.value
    $bits=$scalar -band 4294967295L
    $magnitude=$bits -band 2147483647
    if (($scalar -shr 33) -ne 0 -or $magnitude -eq 0 -or $magnitude -ge 2139095039) { throw "outside finite fixture domain" }
    # Verify the nearest-even result against both adjacent midpoints in units of 2^-298.
    $v=(Get-SignedUnits $bits) -shl 149
    $a=(Get-SignedUnits ($bits-1)) -shl 149
    $b=(Get-SignedUnits ($bits+1)) -shl 149
    $u=2*$s-$v
    if ($u -lt [bigint]::Min($a,$b) -or $u -gt [bigint]::Max($a,$b) -or
        ((($u -eq $a) -or ($u -eq $b)) -and ($bits -band 1)) -or
        (($scalar -shr 32) -ne [int]($s -ne $v))) { throw "rounding" }
    return @{exact=$s;bits=$bits;steps=[long]$r.steps}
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
