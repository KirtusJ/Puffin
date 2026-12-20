$ErrorActionPreference='Stop'
if (![BitConverter]::IsLittleEndian) { throw "little-endian host required" }
$source=Join-Path $PSScriptRoot '../../../transformer/checkpoints/span/direct.rbt'
$folder=Join-Path $Emperor 'mathematics'
# Read the pre-split source layout only if the new folder is absent.
if (!(Test-Path -LiteralPath $folder)) { $folder=Join-Path $Emperor 'science' }
$dot=Join-Path $folder 'dot32.emp'
$round=Join-Path $folder 'round32.emp'
function Confirm-File([string]$Path,[string]$Hash) {
    if ((Get-FileHash -LiteralPath $Path).Hash -ne $Hash) { throw "unexpected file $Path" }
}
Confirm-File $source '57f75f7da7bc093bdeecc914ad24b7e35e0de6c805defd40d59dd7a01ffcaf82'
Confirm-File $dot 'd1d420810e8e22cf69b6a475c62ba7f9ae757930689006f83bf862bca4dcb63b'
Confirm-File $round '92a0bf2311cadc2a8a31e758557552b23fb7cf6efb335d1fda951a358b2d3c38'
$dir=(New-Item -Path $Work -ItemType Directory).FullName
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
