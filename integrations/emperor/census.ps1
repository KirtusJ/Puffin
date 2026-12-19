# Verify the distillation window census. No Python dependency.
param([Parameter(Mandatory)][string] $Runner)
$ErrorActionPreference = 'Stop'
$Runner=(Resolve-Path -LiteralPath $Runner).ProviderPath
$update=Join-Path $PSScriptRoot 'windows.emp'
$finish=Join-Path $PSScriptRoot 'targets.emp'
$dir=Join-Path $PSScriptRoot '../../transformer/evidence/recall/distillation'
$path=[IO.Path]::GetTempFileName()
$script:checks=0

function Test-WindowCensus {
    param([byte[]] $Bytes, [long] $Expected=-1, [int] $Budget=27767)
    [IO.File]::WriteAllBytes($path,$Bytes)
    $log = & $Runner $update $finish $path 8 $Budget
    $code = $LASTEXITCODE
    $r = $log | ConvertFrom-Json
    if ($null -eq $r) { throw 'no result' }
    if ($Expected -lt 0) {
        if ($code -eq 0 -or $r.value -ne '' -or $r.output -ne '') { throw 'veto failed' }
    } elseif ($code -ne 0 -or $r.phase -ne 6 -or $r.status -ne 0 -or
              $r.accepted -ne 16384 -or $r.steps -ne '27767' -or $r.value -ne [string]$Expected) {
        throw $log
    }
    $script:checks++
}

try {
    $manifest = Get-Content -LiteralPath (Join-Path $dir 'manifest.json') -Raw | ConvertFrom-Json
    $file = [IO.File]::ReadAllBytes((Join-Path $dir 'census.bin'))
    if ($manifest.Count -ne 2048 -or $file.Length -ne 16384) { throw 'length' }
    $expected=0
    for ($i=0; $i -lt 2048; $i++) {
        if ([BitConverter]::ToUInt32($file,8*$i) -ne $i -or
            [BitConverter]::ToUInt16($file,8*$i+4) -ne $manifest[$i][1] -or
            [BitConverter]::ToUInt16($file,8*$i+6) -ne $manifest[$i][2]) { throw 'manifest' }
        $expected+=$manifest[$i][2]
    }
    Test-WindowCensus $file $expected
    Test-WindowCensus $file -1 27766
    foreach ($n in 0,8,16376,16383,16385,16392) {
        $copy=$file.Clone()
        [array]::Resize([ref]$copy,$n)
        Test-WindowCensus $copy -1 50000
    }
    foreach ($i in 0,28,29,2047) {
        $copy=$file.Clone()
        $copy[8*$i]=$copy[8*$i] -bxor 1
        Test-WindowCensus $copy
        foreach ($bad in 0,257,65535) {
            $copy=$file.Clone()
            [BitConverter]::GetBytes([uint16]$bad).CopyTo($copy,8*$i+6)
            Test-WindowCensus $copy
        }
    }
    # Deliberate blind spot. Two legal lengths can cancel. The manifest still differs.
    $copy=$file.Clone()
    foreach ($step in 1,-1) {
        $k=if ($step -eq 1) { 7 } else { 1900 }
        while ($manifest[$k][2]+$step -notin 1..256) { $k++ }
        [BitConverter]::GetBytes([uint16]($manifest[$k][2]+$step)).CopyTo($copy,8*$k+6)
    }
    Test-WindowCensus $copy $expected
    Write-Output "$checks checks. $expected targets. Compensating mutations preserved this census."
} finally {
    Remove-Item -LiteralPath $path
}
