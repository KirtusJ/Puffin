# Optional source listing and independent image check. Pass a new directory to emit copies.
param([string] $Destination)
$ErrorActionPreference = 'Stop'
if ($Destination) {
    $root = (New-Item -ItemType Directory -Path $Destination).FullName
}
$body = [Collections.Generic.List[byte]]::new()
function Add-Cell {
    param([byte] $Op, [byte] $X=0, [byte] $Y=0, [byte] $Z=0, [uint32] $K=0)
    $body.AddRange([byte[]]($Op,$X,$Y,$Z))
    $body.AddRange([BitConverter]::GetBytes($K))
}

function Write-EmperorImage {
    param([string] $File, [int] $Width, [int] $Size)
    if (-not [BitConverter]::IsLittleEndian) { throw 'requires little endian' }
    $header = [byte[]](0xa7,0x43,0x52,0x1a,1,1,0,0)
    foreach ($n in ($body.Count/8),$Width,$Size,0) {
        $header += [BitConverter]::GetBytes([uint16]$n)
    }
    $bytes = [byte[]]($header + $body.ToArray())
    if ($Destination) {
        [IO.File]::WriteAllBytes((Join-Path $root $File),$bytes)
    } else {
        $source = [IO.File]::ReadAllBytes((Join-Path $PSScriptRoot $File))
        if ([BitConverter]::ToString($bytes) -ne [BitConverter]::ToString($source)) {
            throw "image mismatch $File"
        }
    }
    Write-Output "$File $($bytes.Length) bytes"
    $body.Clear()
}

# State carries complete rows, per-position hits, ties, then 32 reserved and 32 count bits.
Add-Cell 5 1
foreach ($i in 2..7) {
    Add-Cell 1 15 -K (8*($i-1))
    Add-Cell 5 $i 15
}
Add-Cell 1 15 -K 32
Add-Cell 0x19 7 7 15
Add-Cell 1 15 -K 56
Add-Cell 5 8 15
Add-Cell 1 9 -K 64
Add-Cell 1 11 -K 1
Add-Cell 1 12 -K 3
Add-Cell 1 13 -K 4
Add-Cell 0x21 0 0 8
Add-Cell 0x23 0
Add-Cell 0x33 0 8 -K 48
Add-Cell 1 14
foreach ($i in 2..5) {
    Add-Cell 4 10 9
    Add-Cell 0x10 9 9 11
    Add-Cell 0x21 0 10 12
    Add-Cell 0x23 0
    if ($i -in 2,5) { Add-Cell 0x15 15 10 11 } else { Add-Cell 0x19 15 10 11 }
    Add-Cell 0x10 $i $i 15
    Add-Cell 0x10 14 14 15
    Add-Cell 0x20 1 10 0
    Add-Cell 0x10 15 6 11
    Add-Cell 0x22 6 15 1
}
Add-Cell 0x20 2 14 13
Add-Cell 0x10 15 1 11
Add-Cell 0x22 1 15 2
Add-Cell 0x32 1
Add-Cell 0x10 7 7 8
Add-Cell 0x45 1
foreach ($i in 2..6) {
    Add-Cell 1 15 -K (8*($i-1))
    Add-Cell 0x45 $i 15
}
Add-Cell 1 15 -K 32
Add-Cell 0x18 14 7 15
Add-Cell 1 15 -K 48
Add-Cell 0x45 14 15
Add-Cell 0 7
Write-EmperorImage 'update.emp' 256 56

Add-Cell 1 1 -K 48
Add-Cell 5 2 1
Add-Cell 1 3 -K 32
Add-Cell 0x19 2 2 3
Add-Cell 0x21 0 0 2
Add-Cell 0x23 0
Add-Cell 5 4
Add-Cell 0 4
Write-EmperorImage 'finish.emp' 56 0

# Strict finalizer. A count of 36 and zero reserved bits are one u64 comparison.
Add-Cell 1 1 -K 48
Add-Cell 5 2 1
Add-Cell 3 3 -K 36
Add-Cell 0x20 0 2 3
Add-Cell 0x23 0
Add-Cell 5 4
Add-Cell 1 5 -K 37
Add-Cell 1 9 -K 1
foreach ($i in 8,16,24,32) {
    Add-Cell 1 1 -K $i
    Add-Cell 5 6 1
    Add-Cell 0x21 0 6 5
    Add-Cell 0x23 0
    Add-Cell 0x10 7 7 6
    Add-Cell 0x10 6 6 9
    Add-Cell 0x21 0 4 6
    Add-Cell 0x23 0
}
# Hits <= 3 * records + complete and hits + ties <= 4 * records.
Add-Cell 1 8 -K 109
Add-Cell 0x10 8 8 4
Add-Cell 0x21 0 7 8
Add-Cell 0x23 0
Add-Cell 1 1 -K 40
Add-Cell 5 6 1
Add-Cell 0x10 7 7 6
Add-Cell 1 8 -K 145
Add-Cell 0x21 0 7 8
Add-Cell 0x23 0
Add-Cell 0 4
Write-EmperorImage 'group36.emp' 56 0

# Window census. State is (targets u64, zero u32, next ordinal u32).
Add-Cell 5 1
Add-Cell 1 2 -K 8
Add-Cell 5 3 2
Add-Cell 1 4 -K 32
Add-Cell 0x19 3 3 4
Add-Cell 1 5 -K 16
Add-Cell 5 5 5
Add-Cell 1 6 -K 24
Add-Cell 1 7 -K 48
Add-Cell 1 8 -K 257
Add-Cell 1 9 -K 1
Add-Cell 0x33 0 5 -K 29
Add-Cell 5 10 6
Add-Cell 3 11 10
Add-Cell 0x20 0 11 3
Add-Cell 0x23 0
Add-Cell 0x19 10 10 7
Add-Cell 0x21 0 0 10
Add-Cell 0x23 0
Add-Cell 0x21 0 10 8
Add-Cell 0x23 0
Add-Cell 0x10 1 1 10
Add-Cell 0x10 6 6 2
Add-Cell 0x10 3 3 9
Add-Cell 0x32 1
Add-Cell 0x45 1
Add-Cell 0x18 10 3 4
Add-Cell 0x45 10 2
Add-Cell 0 3
Write-EmperorImage 'windows.emp' 256 16

Add-Cell 1 2 -K 8
Add-Cell 5 3 2
Add-Cell 3 4 -K 2048
Add-Cell 0x20 0 3 4
Add-Cell 0x23 0
Add-Cell 5 1
Add-Cell 0 1
Write-EmperorImage 'targets.emp' 16 0
